# Task 2 · Unemployment Analysis

Examine unemployment around India's COVID-19 lockdown using monthly estimates
from the supplied state series and a separate series with rural and urban data.
The script cleans the column names and dates, drops blank or incomplete
observations, and keeps the two series separate.

**Dataset** [Unemployment in India on Kaggle](https://www.kaggle.com/datasets/gokulrajkmv/unemployment-in-india)

**Lockdown date** [Government of India order effective 25 March 2020](https://www.pib.gov.in/Pressreleaseshare.aspx?PRID=1607997&lang=2&reg=48)

## Run

```bash
python -m pip install -r requirements.txt
python unemployment_analysis.py
```

Each monthly rate divides the estimated number unemployed by the estimated
labor force in the reporting states or areas. The script reconstructs the labor
force from the number employed and the published unemployment rate. This gives
more weight to observations representing larger labor forces. The published
rates are rounded and coverage varies by month, so the results are approximate.
The script writes two monthly CSV summaries with observation counts and saves
the trend chart.

## Results

The estimated rate across reporting states rose from **8.76% in March 2020**
to **23.95% in April**, an increase of **15.19 percentage points**. It fell to
**10.23% in June** and **7.01% in October**.

| Month | Rural 2019 | Rural 2020 | Urban 2019 | Urban 2020 |
| --- | ---: | ---: | ---: | ---: |
| May | 6.31% | 22.57% | 8.59% | 25.87% |
| June | 7.70% | 10.58% | 8.25% | 12.07% |

The May jump appeared in both rural and urban observations. The June gap was
smaller. This period is too short to establish a recurring seasonal pattern.
The timing coincides with the lockdown, and the data alone cannot isolate its
effect. The increase in both areas supports monitoring both when planning
employment support. Tracking labor-force participation alongside unemployment
would help distinguish recovery from people leaving the labor force.

![Monthly unemployment estimates across reporting states and by rural or urban area](unemployment_trends.png)
