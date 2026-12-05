"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Elijah McElwee
Date:   12/5/2026

Business Questions:
  1. How much money is tied up in loans that are already late?
  2. Do longer loans pay off for the bank?
  3. Are very small businesses safe to lend to?
"""

import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Make column names lowercase with underscores so they are easy to type
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove duplicate rows so no loan is counted twice
df = df.drop_duplicates()

# Read all date formats and turn junk or impossible dates into NaT
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")

# Keep rows with bad dates because no question uses the date

# Remove $ and commas so the money columns become numbers
for column in ["loan_amount", "profit"]:
    df[column] = df[column].str.replace("$", "", regex=False)
    df[column] = df[column].str.replace(",", "", regex=False).astype(float)

# Keep negative profit because it is the money lost on defaulted loans

# Remove employee counts of 9999 because no small business has that many
df = df[df["employees"] != 9999]

# Fix capitals and spaces first, then fix the two misspellings
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})

# Fill blank regions with Unknown so those loans stay in the totals
df["region"] = df["region"].fillna("Unknown")

# Leave blank credit scores empty because no question uses them

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["loan_amount_millions"] = df["loan_amount"] / 1_000_000
df["profit_thousands"] = df["profit"] / 1000
df["employee_group"] = pd.cut(
    df["employees"],
    bins=[-1, 2, 5, 10, 25, 100, float("inf")],
    labels=["0-2", "3-5", "6-10", "11-25", "26-100", "Over 100"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoans and profit by loan status:")
print(df.groupby("loan_status").agg(loans=("loan_id", "count"), profit=("profit", "sum")).round(0))
total_loans = len(df)
total_profit = df["profit"].sum()
print(f"\nLoans: {total_loans:,} | Total lent: ${df['loan_amount'].sum():,.0f} | "
      f"Total profit: ${total_profit:,.0f}")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How much money is tied up in loans that are already late?
lent_by_status = df.groupby("loan_status")["loan_amount_millions"].sum().sort_values()
print("\nQ1 — money lent by loan status ($ millions):")
print(lent_by_status.round(1))

late = df[df["loan_status"] == "Late"]
still_paying = df[df["loan_status"].isin(["Current", "Late"])]
defaults = df[df["loan_status"] == "Default"]
late_amount = late["loan_amount"].sum()
print(f"Late loans: {len(late)} worth ${late_amount:,.0f}")
print(f"Share of money in loans still being paid: "
      f"{late_amount / still_paying['loan_amount'].sum() * 100:.1f}%")

# Past defaults show how much of a loan the bank loses when it fails
loss_rate = -defaults["profit"].sum() / defaults["loan_amount"].sum()
print(f"Past defaults lost {loss_rate * 100:.1f}% of the amount lent")
print(f"If every late loan defaulted, the bank could lose ${late_amount * loss_rate:,.0f}")
print(f"For comparison, total profit on all loans: ${total_profit:,.0f}")

ax = lent_by_status.plot.barh()
plt.title(f"${late_amount / 1e6:.1f} million is lent out in loans that are already late")
plt.xlabel("Total amount lent ($ millions)")
plt.ylabel("Loan status")
plt.tight_layout()
plt.savefig("charts/q1_money_by_loan_status.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# Finding: 409 late loans hold $42.6 million, 10.7% of money still being repaid.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Do longer loans pay off for the bank?
by_term = df.groupby("term_months").agg(
    loans=("loan_id", "count"),
    amount_lent=("loan_amount", "sum"),
    profit=("profit", "sum"),
    default_rate=("loan_status", lambda s: (s == "Default").mean() * 100),
)
by_term["profit_per_100_lent"] = by_term["profit"] / by_term["amount_lent"] * 100
by_term["avg_loss_per_default"] = defaults.groupby("term_months")["profit"].mean()
print("\nQ2 — results by loan length:")
print(by_term.round(2))

ax = df.groupby("term_months")["profit_thousands"].sum().plot.bar(rot=0)
plt.title("60-month loans made money; 84-month loans lost the most")
plt.xlabel("Loan length (months)")
plt.ylabel("Total profit ($ thousands)")
plt.tight_layout()
plt.savefig("charts/q2_profit_by_loan_length.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# Finding: 60-month loans earned $1.0 million, but 84-month loans lost $1.3 million.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Are very small businesses safe to lend to?
by_size = df.groupby("employee_group", observed=True).agg(
    loans=("loan_id", "count"),
    profit=("profit", "sum"),
    default_rate=("loan_status", lambda s: (s == "Default").mean() * 100),
)
print("\nQ3 — results by number of employees:")
print(by_size.round(1))

# "Very small" means 5 or fewer employees
very_small = df[df["employees"] <= 5]
over_25 = df[df["employees"] > 25]
print(f"5 or fewer employees: {len(very_small)} loans, profit ${very_small['profit'].sum():,.0f}, "
      f"default rate {(very_small['loan_status'] == 'Default').mean() * 100:.1f}%")
print(f"Over 25 employees: {len(over_25)} loans, profit ${over_25['profit'].sum():,.0f}, "
      f"default rate {(over_25['loan_status'] == 'Default').mean() * 100:.1f}%")

ax = df.groupby("employee_group", observed=True)["profit_thousands"].sum().plot.bar(rot=0)
plt.title("Loans to the smallest businesses lost the most money")
plt.xlabel("Number of employees")
plt.ylabel("Total profit ($ thousands)")
plt.tight_layout()
plt.savefig("charts/q3_profit_by_business_size.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# Finding: Businesses with 5 or fewer employees lost the bank $1.4 million.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
