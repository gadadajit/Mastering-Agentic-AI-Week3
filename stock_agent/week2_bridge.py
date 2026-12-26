"""Use the Week 2 Pinecone client and embedding model in their own environment."""
import sys,json,tempfile,sqlite3,os
from pathlib import Path

def sync_web(index, namespace, records, create_embeddings):
    existing = index.fetch(ids=[r["id"] for r in records], namespace=namespace).vectors
    changed = []
    counts = {"written": 0, "unchanged": 0, "older": 0}
    for record in records:
        old = existing.get(record["id"])
        meta = record["metadata"]
        if old and old.metadata.get("fingerprint") == meta["fingerprint"]:
            counts["unchanged"] += 1
        elif old and (old.metadata.get("period_end", ""), old.metadata.get("retrieved", "")) > (
                meta["period_end"], meta["retrieved"]):
            counts["older"] += 1
        else:
            changed.append(record)
    if changed:
        vectors = create_embeddings().embed_documents([r["metadata"]["text"] for r in changed])
        batch = [dict(r, values=v) for r, v in zip(changed, vectors, strict=True)]
        written = index.upsert(vectors=batch, namespace=namespace).upserted_count
        if written != len(batch):
            raise RuntimeError("Incomplete Pinecone upsert")
        counts["written"] = written
    return counts


def keyword_fetch(index, namespace, matches):
    """Rank IDs locally, then read matching text and metadata from Pinecone."""
    from langchain_core.documents import Document
    if not matches:
        return []
    records = index.fetch(ids=[doc.id for doc, _ in matches], namespace=namespace).vectors
    found = []
    for doc, score in matches:
        record = records.get(doc.id)
        if not record:
            continue
        metadata = dict(record.metadata or {})
        text = metadata.pop("text", None)
        if text:
            found.append((Document(id=doc.id, page_content=text, metadata=metadata), score))
    return found


def main():
    root=Path(sys.argv[1]); a=json.load(sys.stdin)
    sys.path.insert(0,str(root))
    from dotenv import load_dotenv
    for key in ("PINECONE_API_KEY","OPENROUTER_API_KEY"):
        if not os.getenv(key): os.environ.pop(key,None)
    load_dotenv(root/".env")
    from query import retrieve,build_metadata_filter
    from openai import APIError
    from ingest import connect
    from pinecone import Pinecone
    pc=Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    idx=connect(pc,a["index"],create=False)
    if a.get("operation") == "sync_web":
        from ingest import create_embeddings
        print(json.dumps(sync_web(idx, a["namespace"], a["records"], create_embeddings)))
        return
    filt=build_metadata_filter(ticker=a["ticker"],fiscal_year=a["year"])
    # Backup read-only local data; Week 2 opener initializes schema, so isolate writes.
    method = "dense"
    if a["db"]:
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bm25.db"
            with sqlite3.connect(Path(a["db"]).as_uri()+"?mode=ro",uri=True) as src,sqlite3.connect(path) as dst:
                src.backup(dst)
            try:
                found=retrieve(a["question"],idx,a["namespace"],5,filt,"hybrid",a["index"],str(path))
                method = "hybrid"
            except APIError:
                matches=retrieve(a["question"],idx,a["namespace"],5,filt,"bm25",a["index"],str(path))
                found=keyword_fetch(idx,a["namespace"],matches)
                method = "keyword_fetch"
    else:
        found=retrieve(a["question"],idx,a["namespace"],5,filt,"dense")
    rows=[]
    manifest={}
    if (root/"source_manifest.json").exists(): manifest=json.loads((root/"source_manifest.json").read_text())
    for d,score in found:
        m=d.metadata
        if m.get("ticker")!=a["ticker"] or (a["year"] is not None and m.get("fiscal_year")!=a["year"]): continue
        ref=manifest.get(m.get("document_id",""),{})
        published=ref.get("published") or m.get("published")
        if (m.get("period_end") or "")>a["as_of"] or (published and published>a["as_of"]): continue
        rows.append({"excerpt":d.page_content,"fiscal_year":m.get("fiscal_year"),"retrieval":method,"document_id":m.get("document_id"),"source":m.get("source"),"page":m.get("page"),"chunk":m.get("chunk"),"period_end":m.get("period_end"),"published":published,"url":ref.get("url") or m.get("url"),"publication_unverified":not bool(published),"score":float(score)})
    print(json.dumps(rows))
if __name__=="__main__":
    from openai import AuthenticationError
    try:
        main()
    except AuthenticationError:
        sys.exit(41)
