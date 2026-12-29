"""Take our 20 companies out of the open Yahoo Finance dataset on Hugging Face (defeatbeta/yahoo-finance-data, licence ODC-BY)
and save long/NAME.csv in the same layout as the Nasdaq files. Needs: pip install duckdb"""
import os
import duckdb
STOCKS = "GOOGL NVDA AAPL MSFT AMZN META TSLA INTC JPM GS JNJ PFE XOM CVX NEE WMT KO BA CAT DIS".split()
URL = "https://huggingface.co/datasets/defeatbeta/yahoo-finance-data/resolve/main/data/US/stock_prices.parquet"
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "long"), exist_ok=True)
con = duckdb.connect()
print(con.sql(f"describe select * from read_parquet('{URL}')").fetchall())
con.execute(f"create table p as select * from read_parquet('{URL}') where symbol in {tuple(STOCKS)} and cast(report_date as date) between date '2006-12-29' and date '2026-12-24'")
for k in STOCKS:
    rows = con.execute("select distinct cast(report_date as date) d, close, open, high, low from p where symbol = ? order by d", [k]).fetchall()
    with open(os.path.join(HERE, "long", k + ".csv"), "w") as f:
        f.write("Date,Close/Last,Open,High,Low\n")
        f.writelines(f"{d:%m/%d/%Y},{float(c)},{float(o)},{float(h)},{float(l)}\n" for d, c, o, h, l in rows)
    print(k, len(rows), rows[0][0], rows[-1][0], flush=True)
