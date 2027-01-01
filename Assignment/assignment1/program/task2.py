print("name: Manibala")
print("reg no: 1924260190")

import numpy as np, pandas as pd, sqlite3
rng=np.random.default_rng(2026)
hubs=pd.DataFrame({"hub_id":[f"H{i:03d}" for i in range(1,41)],
 "zone":rng.choice(["Urban","Suburban","Outskirts"],40,p=[.5,.3,.2]),
 "avg_distance_km":rng.normal(4.5,1.5,40).round(1).clip(1),
 "num_riders":rng.integers(6,30,40),
 "kitchen_type":rng.choice(["Cloud","Restaurant","Premium"],40,p=[.6,.3,.1])})
hubs.loc[rng.choice(40,3,replace=False),"avg_distance_km"]=np.nan
dates=pd.date_range("2025-01-01",periods=365)
weather=pd.DataFrame({"date":dates.strftime("%Y-%m-%d"),
 "rain_mm":rng.gamma(.4,12,365).round(1),"temp_c":rng.normal(30,3,365).round(1)})
n=5000
orders=pd.DataFrame({"order_id":np.arange(1,n+1),"hub_id":rng.choice(hubs.hub_id,n),
 "date":rng.choice(dates.strftime("%d-%m-%Y"),n),"hour":rng.integers(10,24,n)})
d=pd.to_datetime(orders.date,format="%d-%m-%Y")
true = np.where(d.dt.day_of_week >= 5, "Weekend", "Weekday")
orders["day_type"]=[rng.choice([v,v.lower(),v.upper()]) for v in true]
rain=d.dt.strftime("%Y-%m-%d").map(weather.set_index("date").rain_mm)
dist=orders.hub_id.map(hubs.set_index("hub_id").avg_distance_km).fillna(4.5)
peak=orders.hour.isin([12,13,20,21,22]).astype(int)
orders["order_value"]=(250+120*peak+40*(true=="Weekend")+2*rain+rng.normal(0,40,n)).round()
orders["delay_min"]=(4+.3*rain+5*peak+.8*dist+rng.normal(0,2.5,n)).round(1)
orders.loc[rng.choice(n,150,False),"order_value"]=np.nan
orders.loc[rng.choice(n,20,False),"delay_min"]=180
orders.loc[rng.choice(n,8,False),"order_value"]=-100
orders.loc[rng.choice(n,6,False),"delay_min"]=-5
orders=pd.concat([orders,orders.sample(50,random_state=1)],ignore_index=True)
orders.to_csv("orders.csv",index=False); hubs.to_csv("hubs.csv",index=False)
weather.to_json("weather.json",orient="records")
with sqlite3.connect("food_delivery.db") as con:
 orders.to_sql("orders",con,if_exists="replace",index=False)
 hubs.to_sql("hubs",con,if_exists="replace",index=False)
 weather.to_sql("weather",con,if_exists="replace",index=False)
 print(pd.read_sql_query("SELECT COUNT(*) AS total_orders FROM orders",con))
 print(pd.read_sql_query("SELECT o.hub_id,h.zone,COUNT(*) AS n FROM orders o JOIN hubs h ON o.hub_id=h.hub_id GROUP BY o.hub_id,h.zone LIMIT 10",con))
