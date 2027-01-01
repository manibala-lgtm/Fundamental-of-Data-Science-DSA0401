
print("name: Manibala")
print("reg no: 1924260190")

import pandas as pd, joblib
model=joblib.load("delivery_delay_model.joblib")
hubs=pd.read_csv("hubs.csv")
def predict_delivery(hub_id,date,hour,rain_mm):
 h=hubs.loc[hubs.hub_id==hub_id].iloc[0]; day=pd.Timestamp(date)
 x=pd.DataFrame([{"hour":hour,"day_type":"Weekend" if day.day_of_week>=5 else "Weekday",
 "rain_mm":rain_mm,"temp_c":30.0,"zone":h.zone,
 "avg_distance_km":h.avg_distance_km,"num_riders":h.num_riders,
 "kitchen_type":h.kitchen_type,"is_peak":int(hour in [12,13,20,21,22])}])
 delay=float(model.predict(x)[0])
 return round(delay,1),"Late" if delay>15 else "On time"
for case in [("H001","2025-05-12",13,0.0),("H010","2025-06-14",20,8.0),("H025","2025-07-21",16,1.0)]:
 print(case,"=>",predict_delivery(*case))
