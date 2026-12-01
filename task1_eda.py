from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# --------------------------------------------------
# 1. Folder Paths Setup
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILE = DATA_DIR / "raw_superstore_sales.csv"
CLEAN_FILE = DATA_DIR / "cleaned_superstore_sales.csv"

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. Sample Dataset Banana (Agar file nahi hai toh)
# --------------------------------------------------
def create_sample_data(path: Path, rows: int = 1000) -> pd.DataFrame:
    np.random.seed(42)

    categories = {
        "Technology": ["Laptops", "Phones", "Headphones", "Monitors"],
        "Furniture": ["Chairs", "Desks", "Tables", "Bookcases"],
        "Office Supplies": ["Paper", "Pens", "Binders", "Storage"],
    }
    regions = ["North", "South", "East", "West"]
    segments = ["Consumer", "Corporate", "Home Office"]

    cat_list = list(categories.keys())
    picked_cat = np.random.choice(cat_list, size=rows, p=[0.35, 0.25, 0.40])
    picked_subcat = [np.random.choice(categories[c]) for c in picked_cat]

    dates = pd.date_range("2024-01-01", periods=365, freq="D")
    order_dates = np.random.choice(dates, size=rows).astype(str)

    qty = np.random.randint(1, 8, size=rows)
    price = np.round(np.random.uniform(20, 750, size=rows), 2)
    discount = np.random.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=rows)
    sales = np.round(qty * price * (1 - discount), 2)
    profit = np.round(sales * np.random.uniform(-0.15, 0.30, size=rows), 2)

    df = pd.DataFrame({
        "Order_ID": [f"ORD-{1000 + i}" for i in range(rows)],
        "Order_Date": order_dates,
        "Region": np.random.choice(regions, size=rows),
        "Segment": np.random.choice(segments, size=rows),
        "Category": picked_cat,
        "Sub_Category": picked_subcat,
        "Quantity": qty.astype(float),
        "Sales": sales.astype(float),
        "Discount": discount,
        "Profit": profit.astype(float),
    })

    # Missing values add karna
    df.loc[np.random.choice(df.index, 20, replace=False), "Sales"] = np.nan
    df.loc[np.random.choice(df.index, 15, replace=False), "Profit"] = np.nan
    df.loc[np.random.choice(df.index, 10, replace=False), "Quantity"] = np.nan

    # Duplicates add karna
    df = pd.concat([df, df.iloc[:10]], ignore_index=True)

    # Outliers add karna
    outlier_rows = np.random.choice(df.index, 8, replace=False)
    df.loc[outlier_rows[:4], "Sales"] = df["Sales"].max() * 5
    df.loc[outlier_rows[4:], "Profit"] = df["Profit"].min() * 4

    df.to_csv(path, index=False)
    return df


# --------------------------------------------------
# 3. Data Cleaning + IQR Outlier Handling
# --------------------------------------------------
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("Before cleaning shape:", df.shape)

    # Duplicates hatana
    df = df.drop_duplicates().copy()

    # Data types fix karna
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    for col in ["Region", "Segment", "Category", "Sub_Category"]:
        df[col] = df[col].astype("category")

    # Missing values handle karna
    df = df.dropna(subset=["Order_Date"])
    for col in ["Quantity", "Sales", "Profit"]:
        df[col] = df[col].fillna(df[col].median())
    df["Discount"] = df["Discount"].fillna(0.0)
    df["Quantity"] = df["Quantity"].astype(int)

    # IQR method se outliers cap karna
    for col in ["Sales", "Profit", "Quantity"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=low, upper=high)

    # Extra helpful columns
    df["Month"] = df["Order_Date"].dt.to_period("M").astype(str)
    df["Profit_Margin_%"] = np.where(df["Sales"] > 0, (df["Profit"] / df["Sales"]) * 100, 0.0)

    print("After cleaning shape:", df.shape)
    return df


# --------------------------------------------------
# 4. Exploratory Data Analysis (EDA) & Charts
# --------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    print("\n--- INFO ---")
    print(df.info())

    print("\n--- DESCRIBE ---")
    print(df.describe())

    # 1. Histogram & Boxplot
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sns.histplot(df["Sales"], bins=25, kde=True, ax=axes[0, 0])
    axes[0, 0].set_title("Sales Distribution")

    sns.boxplot(x=df["Sales"], ax=axes[0, 1])
    axes[0, 1].set_title("Sales Boxplot (IQR Capped)")

    sns.histplot(df["Profit"], bins=25, kde=True, ax=axes[1, 0])
    axes[1, 0].set_title("Profit Distribution")

    sns.boxplot(x=df["Profit"], ax=axes[1, 1])
    axes[1, 1].set_title("Profit Boxplot (IQR Capped)")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "distributions.png", dpi=300)
    plt.close()

    # 2. Bar Charts (Category & Region)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cat_sales = df.groupby("Category", observed=False)["Sales"].sum().sort_values(ascending=False)
    sns.barplot(x=cat_sales.index, y=cat_sales.values, ax=axes[0])
    axes[0].set_title("Sales by Category")
    axes[0].set_ylabel("Total Sales")

    reg_profit = df.groupby("Region", observed=False)["Profit"].sum().sort_values(ascending=False)
    sns.barplot(x=reg_profit.index, y=reg_profit.values, ax=axes[1])
    axes[1].set_title("Profit by Region")
    axes[1].set_ylabel("Total Profit")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "category_region_bars.png", dpi=300)
    plt.close()

    # 3. Correlation Heatmap
    plt.figure(figsize=(7, 5))
    corr = df[["Quantity", "Sales", "Discount", "Profit", "Profit_Margin_%"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()

    # 4. Line Chart (Monthly Trend)
    monthly = df.groupby("Month", observed=False)[["Sales", "Profit"]].sum().reset_index()
    plt.figure(figsize=(11, 5))
    plt.plot(monthly["Month"], monthly["Sales"], marker="o", label="Sales")
    plt.plot(monthly["Month"], monthly["Profit"], marker="s", label="Profit")
    plt.xticks(rotation=45)
    plt.title("Monthly Sales & Profit Trend")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "monthly_trend.png", dpi=300)
    plt.close()

    # 5. Interactive Plotly Chart (HTML)
    fig_html = px.bar(
        df.groupby(["Category", "Region"], observed=False)["Sales"].sum().reset_index(),
        x="Category",
        y="Sales",
        color="Region",
        barmode="group",
        title="Sales by Category and Region",
    )
    fig_html.write_html(REPORTS_DIR / "interactive_sales.html")

    print("All EDA outputs saved in:", REPORTS_DIR)


if __name__ == "__main__":
    if not RAW_FILE.exists():
        raw_df = create_sample_data(RAW_FILE)
    else:
        raw_df = pd.read_csv(RAW_FILE)

    cleaned_df = clean_dataset(raw_df)
    cleaned_df.to_csv(CLEAN_FILE, index=False)
    print("Cleaned dataset saved to:", CLEAN_FILE)

    run_eda(cleaned_df)