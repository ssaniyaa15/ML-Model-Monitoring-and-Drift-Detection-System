import os
import urllib.request
import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

def generate_synthetic_data(num_samples: int) -> pd.DataFrame:
    """
    Generates synthetic data mimicking the 'Give Me Some Credit' Kaggle dataset.
    This serves as a high-fidelity fallback if downloading fails.
    """
    print(f"Generating {num_samples} synthetic credit records...")
    
    # Target SeriousDlqin2yrs (approx 6.6% delinquency rate)
    SeriousDlqin2yrs = np.random.choice([0, 1], size=num_samples, p=[0.934, 0.066])
    
    # Age: Normal distribution around 52, clipped between 21 and 100
    age = np.random.normal(loc=52, scale=14, size=num_samples).astype(int)
    age = np.clip(age, 21, 100)
    
    # Monthly Income: Log-normal distribution, median around $5400.
    # Introduce ~20% missing values (NaN) like in the real dataset.
    MonthlyIncome = np.random.lognormal(mean=8.5, sigma=0.8, size=num_samples)
    MonthlyIncome = np.clip(MonthlyIncome, 100, 50000)
    nan_mask_income = np.random.random(num_samples) < 0.20
    MonthlyIncome[nan_mask_income] = np.nan
    
    # NumberOfDependents: Poisson distribution with mean 0.75.
    # Introduce ~2.5% missing values (NaN).
    NumberOfDependents = np.random.poisson(lam=0.75, size=num_samples).astype(float)
    nan_mask_dep = np.random.random(num_samples) < 0.025
    NumberOfDependents[nan_mask_dep] = np.nan
    
    # RevolvingUtilizationOfUnsecuredLines: Skewed distribution. 
    # High delinquency relates to higher utilization.
    base_util = np.random.exponential(scale=0.3, size=num_samples)
    # Delinquents have higher utilization
    base_util[SeriousDlqin2yrs == 1] += np.random.uniform(0.5, 2.0, size=sum(SeriousDlqin2yrs == 1))
    RevolvingUtilizationOfUnsecuredLines = np.clip(base_util, 0.0, 3.0)
    
    # Delinquency history features (Poisson distributions, higher for delinquents)
    def gen_delinquency_feature(base_lam, delinquent_add, size):
        lam = np.full(size, base_lam)
        lam[SeriousDlqin2yrs == 1] += delinquent_add
        return np.random.poisson(lam=lam)

    NumberOfTime30_59DaysPastDueNotWorse = gen_delinquency_feature(0.1, 1.5, num_samples)
    NumberOfTime60_89DaysPastDueNotWorse = gen_delinquency_feature(0.05, 1.0, num_samples)
    NumberOfTimes90DaysLate = gen_delinquency_feature(0.08, 2.0, num_samples)
    
    # DebtRatio: skewed. If income is missing, DebtRatio is often very high (acts as total debt).
    DebtRatio = np.random.exponential(scale=0.3, size=num_samples)
    # Replicate high debt ratios for missing income
    DebtRatio[nan_mask_income] = np.random.uniform(50, 3000, size=sum(nan_mask_income))
    
    # NumberOfOpenCreditLinesAndLoans: Poisson mean 8.
    NumberOfOpenCreditLinesAndLoans = np.random.poisson(lam=8.0, size=num_samples)
    NumberOfOpenCreditLinesAndLoans = np.clip(NumberOfOpenCreditLinesAndLoans, 0, 30)
    
    # NumberRealEstateLoansOrLines: Poisson mean 1.
    NumberRealEstateLoansOrLines = np.random.poisson(lam=1.0, size=num_samples)
    NumberRealEstateLoansOrLines = np.clip(NumberRealEstateLoansOrLines, 0, 10)
    
    df = pd.DataFrame({
        "SeriousDlqin2yrs": SeriousDlqin2yrs,
        "RevolvingUtilizationOfUnsecuredLines": RevolvingUtilizationOfUnsecuredLines,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": NumberOfTime30_59DaysPastDueNotWorse,
        "DebtRatio": DebtRatio,
        "MonthlyIncome": MonthlyIncome,
        "NumberOfOpenCreditLinesAndLoans": NumberOfOpenCreditLinesAndLoans,
        "NumberOfTimes90DaysLate": NumberOfTimes90DaysLate,
        "NumberRealEstateLoansOrLines": NumberRealEstateLoansOrLines,
        "NumberOfTime60-89DaysPastDueNotWorse": NumberOfTime60_89DaysPastDueNotWorse,
        "NumberOfDependents": NumberOfDependents
    })
    
    return df

def prepare_data():
    """Download or generate the dataset, and create the baseline & shifted batches."""
    data_dir = Path("data")
    batches_dir = data_dir / "current_batches"
    data_dir.mkdir(exist_ok=True)
    batches_dir.mkdir(exist_ok=True)
    
    # URLs of Kaggle Give Me Some Credit datasets (cs-training.csv) on GitHub
    urls = [
        "https://github.com/JLZml/Credit-Scoring-Data-Sets/raw/master/3.%20Kaggle/Give%20Me%20Some%20Credit/cs-training.csv",
        "https://github.com/ChicagoBoothML/MLClassData/raw/master/GiveMeSomeCredit/CreditScoring.csv"
    ]
    
    df = None
    for url in urls:
        try:
            print(f"Attempting to download dataset from {url}...")
            # Set a user-agent to avoid HTTP 403 Forbidden
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response:
                df = pd.read_csv(response)
            
            # Clean up columns if it has unnamed index column
            if "Unnamed: 0" in df.columns:
                df = df.drop(columns=["Unnamed: 0"])
            # Booth dataset might have different column names
            if "SeriousDlqin2yrs" not in df.columns and "SeriousDlqin2Yrs" in df.columns:
                df = df.rename(columns={"SeriousDlqin2Yrs": "SeriousDlqin2yrs"})
                
            print("Successfully downloaded dataset!")
            break
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            
    if df is None:
        print("All downloads failed. Falling back to synthetic credit dataset generation.")
        df = generate_synthetic_data(num_samples=40000)
    
    # Split into 70% reference data and 30% for batch simulation
    split_idx = int(len(df) * 0.7)
    reference_data = df.iloc[:split_idx].copy()
    pool_data = df.iloc[split_idx:].copy()
    
    # Save reference data
    ref_path = data_dir / "reference_data.csv"
    reference_data.to_csv(ref_path, index=False)
    print(f"Saved reference dataset to {ref_path} with {len(reference_data)} rows.")
    
    # We will slice pool_data into 5 batches (each ~ 2000 rows)
    batch_size = 2000
    
    # Batch 1: No Drift
    batch_1 = pool_data.iloc[0:batch_size].copy()
    batch_1.to_csv(batches_dir / "batch_1_no_drift.csv", index=False)
    print("Created batch_1_no_drift.csv")
    
    # Batch 2: Univariate drift in MonthlyIncome (shift mean downwards by 40% and add noise)
    batch_2 = pool_data.iloc[batch_size:2*batch_size].copy()
    batch_2["MonthlyIncome"] = batch_2["MonthlyIncome"] * 0.5
    batch_2.to_csv(batches_dir / "batch_2_univariate_drift_income.csv", index=False)
    print("Created batch_2_univariate_drift_income.csv")
    
    # Batch 3: Univariate drift in RevolvingUtilizationOfUnsecuredLines (scale up utilization)
    batch_3 = pool_data.iloc[2*batch_size:3*batch_size].copy()
    batch_3["RevolvingUtilizationOfUnsecuredLines"] = batch_3["RevolvingUtilizationOfUnsecuredLines"] * 3.0
    batch_3.to_csv(batches_dir / "batch_3_univariate_drift_utilization.csv", index=False)
    print("Created batch_3_univariate_drift_utilization.csv")
    
    # Batch 4: Multivariate correlation drift
    # Let's break the correlation or create a new joint distribution.
    # In normal data, older age is typically associated with slightly higher or stable income.
    # Let's assign low incomes to older people, and high incomes to younger people in this batch.
    batch_4 = pool_data.iloc[3*batch_size:4*batch_size].copy()
    # Sort ages to match with reversed sorted income
    batch_4 = batch_4.sort_values(by="age").reset_index(drop=True)
    incomes = batch_4["MonthlyIncome"].copy()
    # Mask NaNs, sort the non-NaN values descending and assign back
    valid_income_mask = ~incomes.isna()
    sorted_valid_incomes = np.sort(incomes[valid_income_mask])[::-1] # descending
    incomes[valid_income_mask] = sorted_valid_incomes
    batch_4["MonthlyIncome"] = incomes
    # Shuffle slightly so it's not perfectly deterministic, but retains the negative correlation
    batch_4.to_csv(batches_dir / "batch_4_multivariate_drift.csv", index=False)
    print("Created batch_4_multivariate_drift.csv")
    
    # Batch 5: Performance degradation
    # We will flip labels of SeriousDlqin2yrs randomly to 0/1 (introduce ~40% label noise)
    # and corrupt key features like RevolvingUtilizationOfUnsecuredLines (fill with 0s)
    # to severely decay the model F1 score
    batch_5 = pool_data.iloc[4*batch_size:5*batch_size].copy()
    noise_mask = np.random.random(len(batch_5)) < 0.40
    batch_5.loc[noise_mask, "SeriousDlqin2yrs"] = 1 - batch_5.loc[noise_mask, "SeriousDlqin2yrs"]
    batch_5["RevolvingUtilizationOfUnsecuredLines"] = 0.0
    batch_5["NumberOfTimes90DaysLate"] = 0
    batch_5.to_csv(batches_dir / "batch_5_performance_decay.csv", index=False)
    print("Created batch_5_performance_decay.csv")
    
    print("All datasets prepared successfully!")

if __name__ == "__main__":
    prepare_data()
