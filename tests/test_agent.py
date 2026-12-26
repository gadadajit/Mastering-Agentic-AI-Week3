from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from stock_agent.graph import build_graph,initial
from stock_agent.repository import reports,digest,publish
from stock_agent.metrics import calculate

def test_pause_retry_review_and_persist(tmp_path):
    db=tmp_path/"reports.sqlite3"; cp=tmp_path/"cp.sqlite3"
    s=initial("NVDA",2025,"2025-02-28","","fixture-test",True)
    config={"configurable":{"thread_id":s["run_id"]},"recursion_limit":70}
    with SqliteSaver.from_conn_string(str(cp)) as saver:
        graph=build_graph(saver,db)
        out=graph.invoke(s,config)
        assert out["__interrupt__"][0].value["type"]=="clarification"
        assert reports(db)==[]
    with SqliteSaver.from_conn_string(str(cp)) as saver:
        graph=build_graph(saver,db)
        out=graph.invoke(Command(resume="5 years"),config)
        assert out["__interrupt__"][0].value["type"]=="review"
        assert any(x.get("retry") for x in out["trace"])
        assert out["draft"]["mode"]=="fixture-test"
        assert out["draft"]["suitability"]=="Insufficient evidence"
        assert reports(db)==[]
        h=digest(out["draft"])
        final=graph.invoke(Command(resume={"decision":"approve","hash":h}),config)
        assert final["status"]=="published"
        assert len(reports(db))==1
        assert publish(db,final)==final["report_id"]
        assert len(reports(db))==1

def test_reject_not_saved(tmp_path):
    db=tmp_path/"db.sqlite3"
    s=initial("NVDA",2025,"2025-02-28","5y","fixture-test")
    cfg={"configurable":{"thread_id":s["run_id"]},"recursion_limit":70}
    with SqliteSaver.from_conn_string(str(tmp_path/"cp")) as saver:
        g=build_graph(saver,db)
        out=g.invoke(s,cfg)
        result=g.invoke(Command(resume={"decision":"reject","hash":digest(out["draft"])}),cfg)
        assert result["status"]=="rejected"
        assert reports(db)==[]

def test_metrics():
    m=calculate({"adjusted_close":[100+i for i in range(220)],"currency":"USD","raw_close":319,"eps_basis_verified":False},{"revenue":120,"previous_revenue":100,"diluted_eps":2,"currency":"USD"})
    assert m["revenue_growth"]["value"]==20
    assert m["sma200"]["value"]==219.5
    assert m["fy_pe"]["value"] is None
