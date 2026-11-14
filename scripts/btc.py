import json, urllib.request, pandas as pd
from market import analysis as A, backtest as B
def kl(iv, n=1000):
    u=f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval={iv}&limit={n}"
    d=json.load(urllib.request.urlopen(u,timeout=20))
    df=pd.DataFrame(d).iloc[:,:7]; df.columns=["t","open","high","low","close","volume","ct"]
    df.index=pd.to_datetime(df.t,unit="ms").rename("date"); df=df[["open","high","low","close","volume","ct"]].astype(float)
    return df
now=pd.Timestamp.utcnow().value//10**6
last=float(json.load(urllib.request.urlopen("https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"))["price"])
print("BTC anlık",last,"UTC",pd.Timestamp.utcnow().strftime("%H:%M"))
lv=[0,0.236,0.382,0.5,0.618,0.705,0.786,0.886,1]
src={"1m":kl("1m"),"5m":kl("5m"),"15m":kl("15m"),"1h":kl("1h"),"4h":kl("4h"),"1d":kl("1d")}
m1=kl("1m",1000); m5=src["5m"]
src["10m"]=m5.resample("10min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum","ct":"last"}).dropna()
for iv in ["1m","5m","10m","15m","1h","4h","1d"]:
    df=src[iv]; c=df[df.ct<now].drop(columns="ct")  # yalnız kapanmış mum
    if iv=="10m": c=c.iloc[:-1]
    f=A.fib(c.iloc[-250:],lv); pos=None if not f else round((f["top"]-last)/(f["top"]-f["dip"]),3)
    st=A.state(c,5); sg=A.signal(c,5,2.0); _,bt=B.run(c,5,2.0,10,100000,0.01)
    chg=round((last/c.close.iloc[-min(len(c),24)]-1)*100,2)
    print(f"{iv:>3} fib={pos} dip={f and round(f['dip'])} tepe={f and round(f['top'])} trend={st['trend']}/{st['last_break']} zone={st['zone']} swH={st['swing_high']} swL={st['swing_low']} atr={st['atr14']} 24bar%={chg} sinyal={sg and (sg['dir'],sg['kind'],round(sg['stop']))} | BT n={bt['trades']} expR={bt['expectancy_R']} PF={bt['profit_factor']}")
# korelasyon: BIST adayları vs BTC günlük getiri
import borsapy as bp
btc=src["1d"].close.pct_change(); btc.index=btc.index.normalize()
x=bp.Ticker("XU100").history(period="1y",interval="1d",adjust=False)
for s in ["XU100","TRGYO","BEGYO","PCILT"]:
    h=bp.Ticker(s).history(period="1y",interval="1d",adjust=False); col="Close" if "Close" in h else "close"
    r=h[col].pct_change(); r.index=pd.to_datetime(r.index).tz_localize(None).normalize()
    j=pd.concat([r,btc],axis=1,join="inner").dropna()
    print("korelasyon",s,"~BTC günlük:",round(j.corr().iloc[0,1],2),"n=",len(j))
