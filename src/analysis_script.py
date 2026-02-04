import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.utils import to_long_format

def run_analysis():
    # 1. Load Data
    print("Loading data...")
    df = pd.read_csv('../data/telco_customer_snapshots.csv')
    df['month'] = pd.to_datetime(df['month'])
    
    # 2. Prepare Data for Time-Varying Cox Regression
    # We need (id, start, stop, event, covariates...)
    # Since our data is already in "long" format (snapshots), we just need to define start/stop times.
    # We'll map each month to an integer 0, 1, 2...
    
    # Sort by customer and time
    df = df.sort_values(['customer_id', 'month'])
    
    # Create time steps
    # We can use 'tenure_days' as the time variable, but it's easier to align everything to the study timeline 
    # for the "Time Varying" aspect if we want to capture calendar effects, 
    # BUT for Churn, usually "Tenure" is the timeline. 
    # Let's use Tenure as the timescale.
    
    # However, generating start/stop for Tenure based on snapshots:
    # Snapshot 1: Tenure 10 days. 
    # Snapshot 2: Tenure 40 days.
    # So Interval 1 is (10, 40).
    
    # Let's create 'start' and 'stop' columns.
    df['stop'] = df['tenure_days']
    df['start'] = df.groupby('customer_id')['stop'].shift(1).fillna(df['tenure_days'] - 30) 
    # Note: The first record's start is tenure-30 (approx). 
    # Ideally start=0 for new customers, but for existing customers it's left-truncated.
    # For this synthetic simple case, let's treat the observation window as the timeline
    # to avoid complex left-truncation issues for the demo.
    # Actually, let's just use 'Study Time' (Months since start of data) to show the mechanics 
    # of time-varying features, OR use proper Tenure logic.
    # Proper Tenure Logic:
    # If customer joined before data start, they are left-truncated. 
    # Lifelines handles this if we provide (start, stop).
    
    # Let's clean up the start/stop to be strictly increasing
    df['start'] = df['start'].clip(lower=0)
    
    # Define Event
    # event is 1 only in the interval they churned
    # Our data has 'churn_label' 1 in the last row? 
    # The generator sets churn_label=1 in the month they churned.
    
    # Select Features for Model
    features = [
        'customer_id', 'start', 'stop', 'churn_label',
        'customer_age', 'contract_status', 
        'customer_monthly_charge', 'network_outage_seconds',
        'customer_broadband_usage_last_30_days',
        'service_index'
    ]
    
    data_surv = df[features].copy()
    
    # Encode Categorical and Boolean
    data_surv = pd.get_dummies(data_surv, columns=['contract_status', 'service_index'], drop_first=True)
    
    print(f"Data prepared. Rows: {len(data_surv)}")
    
    # 3. Fit Cox Time Varying Fitter
    ctv = CoxTimeVaryingFitter(penalizer=0.1) # Penalizer to handle collinearity/overfitting
    
    print("Fitting Cox Time Varying Model...")
    # fit(data, id_col, event_col, start_col, stop_col)
    ctv.fit(data_surv, id_col='customer_id', event_col='churn_label', start_col='start', stop_col='stop', show_progress=True)
    
    print("\n--- Model Summary ---")
    ctv.print_summary()
    
    # 4. Save Coefficients
    plt.figure(figsize=(10, 6))
    ctv.plot()
    plt.title("Hazard Ratios (Log Scale)")
    plt.tight_layout()
    plt.savefig('../data/hazard_ratios.png')
    print("Saved hazard_ratios.png")
    
    # 4.b Manual Survival Curves by Contract Status
    print("\nManually calculating survival curves for contract statuses...")
    
    # Get Baseline Cumulative Hazard H0(t)
    H0 = ctv.baseline_cumulative_hazard_
    
    # Define hypothetical customer profiles
    contract_statuses = ['In Contract', 'New In Contract', 'Newly OOC', 'OOC']
    
    plt.figure(figsize=(12, 7))
    
    for status in contract_statuses:
        # Calculate partial hazard for a hypothetical customer
        log_hazard = 0
        
        # Calculate contribution for this contract status
        col_name = f'contract_status_{status}'
        if col_name in ctv.params_:
            log_hazard += ctv.params_[col_name] * 1.0
        
        # Add contributions from other covariates at their mean
        for param, coef in ctv.params_.items():
            if 'contract_status' not in param:
                 mean_val = data_surv[param].mean()
                 log_hazard += coef * mean_val
                 
        # S(t) = exp( -H0(t) * exp(linear_predictor) )
        partial_hazard = np.exp(log_hazard)
        survival_curve = np.exp(-H0 * partial_hazard)
        
        plt.plot(survival_curve.index, survival_curve.values, label=status)
    
    plt.title("Estimated Survival Probability by Contract Status (Covariates at Mean)")
    plt.xlabel("Tenure (Days)")
    plt.ylabel("Survival Probability)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('../data/survival_curves_by_contract.png')
    print("Saved survival_curves_by_contract.png")
    
    # 4.c Check Proportional Hazards Assumptions
    print("\n" + "="*60)
    print("PROPORTIONAL HAZARDS ASSUMPTION CHECK")
    print("="*60)
    
    print("\n📊 For CoxTimeVaryingFitter:")
    print("  - Covariates CAN change over time (that's the model's purpose)")
    print("  - The COEFFICIENTS (β) are assumed CONSTANT over time")
    print("  - If you suspect a coefficient changes, interact with time manually\n")
    
    print("\n📈 Coefficient Stability (based on standard errors):")
    print(ctv.summary[['coef', 'se(coef)', 'p']].to_string())
    
    print("\n🔍 Interpretation:")
    print("  - Large se(coef) relative to coef → unstable estimate")
    print("  - Small p-values for key variables → statistically significant effects")
    
    print("\n⚠️  Standard Schoenfeld residual tests are NOT available for CoxTimeVaryingFitter.")
    print("   To test if coefficients truly vary over time, you would need to:")
    print("   1. Create interaction terms like 'covariate * log(time)'")
    print("   2. Refit the model and test if interaction terms are significant\n")
    
    # 5. CLV Calculation (Simplified)
    # CLV = Margin * sum( Survival(t) / (1+d)^t )
    # For a specific customer, we predict their survival curve given their LATEST covariates.
    # We assume 'static' behavior from now on for prediction.
    
    # Pick a few sample customers (one active, high risk, low risk)
    sample_ids = df[df['churn_label']==0]['customer_id'].unique()[:3]
    
    for cid in sample_ids:
        cust_hist = df[df['customer_id'] == cid].iloc[-1:] # Latest state
        monthly_margin = cust_hist['customer_monthly_charge'].values[0] * 0.7 # Assyume 30% cost
        
        # Predict survival curve for next 24 months
        # lifelines predict_survival_function expects covariates. 
        # For CTVF, prediction is valid "given these covariates stay constant".
        
        # We need to format the input for prediction exactly like training data (dummies etc)
        # But predict_survival_function takes a dataframe of covariates.
        
        # Get the row from data_surv corresponding to this customer's last observation
        cust_row = data_surv[(data_surv['customer_id'] == cid) & (data_surv['stop'] == cust_hist['tenure_days'].values[0])]
        
        # Drop model columns not needed for X
        X = cust_row.drop(['customer_id', 'start', 'stop', 'churn_label'], axis=1)
        
        # Predict
        # CoxTimeVaryingFitter doesn't have predict_survival_function because future covariates are unknown.
        # We assume covariates stay constant (the 'X' values) for the future.
        # S(t|x) = exp(-H0(t) * exp(beta*x))
        
        # Get baseline cumulative hazard H0(t)
        H0 = ctv.baseline_cumulative_hazard_
        
        # Get partial hazard exp(beta*x)
        partial_hazard = ctv.predict_partial_hazard(X).values[0]
        
        # Calculate Survival S(t)
        surv_func = np.exp(-H0 * partial_hazard)
        surv_func.columns = [0] # Rename column for consistency with previous code

        
        # Calculate CLV
        # The survival function index is "Tenure". 
        # We want to integrate from Current Tenure onwards.
        current_tenure = cust_row['stop'].values[0]
        
        # Filter survival function for future times t > current_tenure
        future_surv = surv_func[surv_func.index > current_tenure]
        
        if len(future_surv) == 0:
             # Extend prediction if model timeline exceeds data
             # For now, just print what we have
             print(f"Customer {cid}: No future prediction range (Model limit).")
             continue
             
        # Discount rate (monthly)
        d = 0.01 # 1% monthly
        
        clv = 0
        for t in future_surv.index:
            # t is future tenure. 
            # period 'k' from now is (t - current_tenure) / 30 approx months
            months_out = (t - current_tenure) / 30
            if months_out <= 0: continue
            
            prob_survival = future_surv.loc[t].values[0]
            # S(t|X) / S(current_tenure|X)
            
            # Get S(current_tenure) from our manually calculated curve
            # Use 'asof' to get the value at current_tenure (or most recent prior time)
            try:
                s_current = surv_func.asof(current_tenure).values[0]
            except:
                s_current = 1.0
                
            if s_current == 0:
                prob_survival_cond = 0
            else:
                prob_survival_cond = prob_survival / s_current
            
            clv += (monthly_margin * prob_survival_cond) / ((1 + d) ** months_out)
            
            if months_out > 24: break # Cap at 2 years
            
        print(f"Customer {cid}: Current Tenure {current_tenure} Days. Est. CLV (24m): ${clv:.2f}")

if __name__ == "__main__":
    run_analysis()
