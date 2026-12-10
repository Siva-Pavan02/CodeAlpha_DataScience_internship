from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def load_data(path):
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    data = data.rename(
        columns={
            "Region": "State",
            "Date": "Month",
            "Estimated Unemployment Rate (%)": "Rate",
            "Estimated Employed": "Employed",
        }
    )
    data["Month"] = pd.to_datetime(
        data["Month"].str.strip(), format="%d-%m-%Y", errors="coerce"
    )
    data["Rate"] = pd.to_numeric(data["Rate"], errors="coerce")
    data["Employed"] = pd.to_numeric(data["Employed"], errors="coerce")
    data = data.dropna(subset=["State", "Month", "Rate", "Employed"]).drop_duplicates()

    # Estimate labor force from employment and the published unemployment rate.
    data = data.loc[data["Rate"].between(0, 100, inclusive="left")].copy()
    data = data.loc[data["Employed"] > 0].copy()
    data["Labor force"] = data["Employed"] / (1 - data["Rate"] / 100)
    data["Unemployed"] = data["Labor force"] - data["Employed"]
    return data


def summarize(data, groups):
    monthly = data.groupby(groups).agg(
        labor_force=("Labor force", "sum"),
        unemployed=("Unemployed", "sum"),
        observations=("Rate", "size"),
    )
    monthly["Rate (%)"] = 100 * monthly["unemployed"] / monthly["labor_force"]
    return monthly[["Rate (%)", "observations"]].reset_index()


def main():
    project_dir = Path(__file__).resolve().parent
    by_area = load_data(project_dir / "data" / "unemployment_by_area.csv")
    in_2020 = load_data(project_dir / "data" / "unemployment_2020.csv")

    # Keep rural and urban observations separate from the 2020 state series.
    area_monthly = summarize(by_area, ["Month", "Area"])
    overall = summarize(in_2020, ["Month"])
    area_monthly.to_csv(project_dir / "monthly_by_area.csv", index=False, float_format="%.4f")
    overall.to_csv(project_dir / "monthly_2020.csv", index=False, float_format="%.4f")
    peak = overall.loc[overall["Rate (%)"].idxmax()]
    march = overall.loc[overall["Month"].dt.month == 3, "Rate (%)"].iloc[0]
    print(f"Clean observations: {len(by_area)} by area, {len(in_2020)} in the 2020 state series")
    print(overall.round(2).to_string(index=False))
    print(f"March: {march:.2f}% | Peak: {peak['Month']:%B %Y} at {peak['Rate (%)']:.2f}%")
    print(f"March to peak: {peak['Rate (%)'] - march:+.2f} percentage points")

    # Compare May and June with the same months one year earlier.
    comparable = area_monthly[area_monthly["Month"].dt.month.isin([5, 6])].copy()
    comparable["Year"] = comparable["Month"].dt.year
    comparable["Calendar month"] = comparable["Month"].dt.month_name()
    comparison = comparable.pivot(index=["Calendar month", "Area"], columns="Year", values="Rate (%)")
    comparison["Change (pp)"] = comparison[2020] - comparison[2019]
    print("\nSame-month comparison by area")
    print(comparison.round(2).to_string())

    figure, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    axes[0].plot(overall["Month"], overall["Rate (%)"], marker="o", color="#125878")
    axes[0].set_title("Estimated unemployment across reporting states in 2020", loc="left")
    for area, rows in area_monthly.groupby("Area"):
        axes[1].plot(rows["Month"], rows["Rate (%)"], marker="o", label=area)
    axes[1].set_title("Estimated unemployment by rural and urban area", loc="left")
    axes[1].legend()
    month_series = [overall["Month"], area_monthly["Month"]]
    for axis, months in zip(axes, month_series):
        axis.axvline(pd.Timestamp("2020-03-25"), color="0.35", linestyle="--", linewidth=1)
        axis.set_ylabel("Unemployment rate (%)")
        axis.set_ylim(bottom=0)
        axis.set_xticks(months.drop_duplicates().sort_values().iloc[::2])
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Unemployment in India around the COVID-19 lockdown")
    figure.supxlabel("Dashed line marks the start of the national lockdown on 25 March 2020")
    figure.savefig(project_dir / "unemployment_trends.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
