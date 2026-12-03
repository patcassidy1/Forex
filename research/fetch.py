import sys, json, pickle, datetime as dt, tomllib
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from forex_agent.data import _yahoo_chart, split_pair
from forex_agent import backtest as bt
from concurrent.futures import ThreadPoolExecutor
pairs = tomllib.load(open(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "config.toml"),"rb"))["trading"]["pairs"]
def hourly(p):
    b,q=split_pair(p); r=_yahoo_chart(f"{b}{q}=X","730d","1h"); qd=r["indicators"]["quote"][0]
    rows=[(t,o,h,l,c) for t,o,h,l,c in zip(r["timestamp"],qd["open"],qd["high"],qd["low"],qd["close"]) if None not in (o,h,l,c)]
    from forex_agent.data import spike_mask
    m=spike_mask([r[4] for r in rows],0.01)
    return [r for r,b in zip(rows,m) if not b]
with ThreadPoolExecutor(4) as ex:
    H=dict(zip(pairs, ex.map(hourly,pairs)))
    D=dict(zip(pairs, ex.map(bt.fetch_bars,pairs)))
pickle.dump({"H":H,"D":D}, open(sys.argv[1],"wb"))
print({p:len(v) for p,v in H.items()})
