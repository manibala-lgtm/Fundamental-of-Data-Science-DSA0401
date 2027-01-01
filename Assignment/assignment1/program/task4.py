print("name: Manibala")
print("reg no: 1924260190")

import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import ttest_ind
d=pd.read_csv("cleaned_food_delivery.csv",parse_dates=["date"])
print(d[["order_value","delay_min"]].describe())
print(d.groupby("zone").delay_min.mean())
figs=[
("histogram_delay.png",lambda:plt.hist(d.delay_min,bins=25,edgecolor="black"),"Delay (minutes)","Orders"),
("boxplot_zone.png",lambda:sns.boxplot(data=d,x="zone",y="delay_min"),"Zone","Delay (minutes)"),
("bar_zone.png",lambda:d.groupby("zone").delay_min.mean().plot(kind="bar"),"Zone","Average delay (minutes)"),
("line_daily.png",lambda:d.groupby("date").delay_min.mean().plot(),"Date","Average delay (minutes)"),
("scatter_rain.png",lambda:plt.scatter(d.rain_mm,d.delay_min,alpha=.25),"Rainfall (mm)","Delay (minutes)")]
for file,draw,xlab,ylab in figs:
 plt.figure(figsize=(7,4)); draw(); plt.title(file.replace("_"," ").replace(".png","").title())
 plt.xlabel(xlab); plt.ylabel(ylab); plt.tight_layout(); plt.savefig(file); plt.show()
plt.figure(figsize=(7,5))
sns.heatmap(d[["order_value","delay_min","rain_mm","temp_c","avg_distance_km","num_riders","hour"]].corr(),annot=True)
plt.title("Correlation Heatmap"); plt.tight_layout(); plt.savefig("heatmap_corr.png"); plt.show()
rainy=d.loc[d.rain_mm>2.5,"delay_min"]; dry=d.loc[d.rain_mm<=2.5,"delay_min"]
print("Rainy mean",rainy.mean(),"Dry mean",dry.mean(),"t-test",ttest_ind(rainy,dry,equal_var=False))
