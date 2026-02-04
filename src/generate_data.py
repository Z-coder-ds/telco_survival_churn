import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_telco_data(n_customers=1000, n_months=36, end_date_str='2024-01-01'):
    print(f"Generating data for {n_customers} customers over {n_months} months...")
    
    end_date = pd.to_datetime(end_date_str)
    start_date = end_date - pd.DateOffset(months=n_months-1)
    dates = pd.date_range(start=start_date, end=end_date, freq='MS')
    
    data_rows = []
    
    # Static Customer Attributes
    customer_ids = range(1, n_customers + 1)
    
    locations = ['Urban', 'Suburban', 'Rural']
    products = ['Fiber', 'DSL', 'Cable']
    technologies = ['FTTP', 'FTTC', 'ADSL']
    suppliers = ['OpenReach', 'CityFibre', 'VirginMedia']
    router_types = ['Basic_Hub', 'Smart_Hub_v1', 'Smart_Hub_v2', 'Mesh_System']
    contract_terms = [12, 18, 24]
    
    customers = []
    for cid in customer_ids:
        # Assign base attributes
        start_tenure = np.random.randint(0, 720) # Tenure in days at start of simulation
        contract_term = np.random.choice(contract_terms, p=[0.2, 0.4, 0.4])
        
        # Random start point in contract cycle (days remaining)
        # If > 0, they are in contract. If < 0, they are OOC.
        days_into_sim_contract = np.random.randint(-365, contract_term * 30)
        
        customers.append({
            'id': cid,
            'age': np.random.randint(18, 85),
            'location': np.random.choice(locations, p=[0.5, 0.3, 0.2]),
            'product': np.random.choice(products),
            'technology': np.random.choice(technologies),
            'supplier': np.random.choice(suppliers),
            'router': np.random.choice(router_types),
            'base_monthly_charge': np.random.uniform(20, 80),
            'contract_term': contract_term, 
            'current_contract_days_remaining': days_into_sim_contract,
            'tenure_days_start': start_tenure,
            'churned': False,
            'churn_date': None
        })

    # Simulate month by month
    for month_idx, date in enumerate(dates):
        month_date = date
        print(f"Simulating {month_date.date()}...")
        
        for cust in customers:
            if cust['churned']:
                continue
            
            # Update dynamic fields
            cust['tenure_days_start'] += 30 # Approx increase
            cust['current_contract_days_remaining'] -= 30
            
            # Determine Contract Status
            days_rem = cust['current_contract_days_remaining']
            term_days = cust['contract_term'] * 30
            
            if days_rem > (term_days - 90) and days_rem <= term_days:
                 status = 'New In Contract'
            elif days_rem > 90:
                status = 'In Contract'
            elif days_rem > 0 and days_rem <= 90:
                status = 'Coming Out Of Contract'
            elif days_rem <= 0 and days_rem > -90:
                status = 'Newly OOC'
            else:
                status = 'OOC'
                
            # OOC Days
            ooc_days = abs(days_rem) if days_rem < 0 else 0
            
            # Usage & Performance (Randomized with some correlation to churn risk)
            usage_base = np.random.normal(200, 50) # GB
            broadband_usage_30 = max(0, usage_base + np.random.normal(0, 20))
            broadband_usage_60 = max(0, usage_base + np.random.normal(0, 20)) # Simplified history
            broadband_usage_90 = max(0, usage_base + np.random.normal(0, 20))
            
            outage_sec = max(0, np.random.exponential(100) if np.random.random() > 0.8 else 0)
            service_color = 'Red' if outage_sec > 300 else ('Unknown' if np.random.random() > 0.95 else 'Green')
            
            contacts_30 = np.random.poisson(0.5)
            if service_color == 'Red':
                contacts_30 += np.random.choice([1, 2, 3])
                
            # Churn Logic
            # Base probability
            churn_prob = 0.005 
            
            # Factors increasing churn
            if status == 'OOC': churn_prob += 0.05
            if status == 'Newly OOC': churn_prob += 0.03
            if service_color == 'Red': churn_prob += 0.10
            if contacts_30 > 2: churn_prob += 0.15
            if cust['base_monthly_charge'] > 60: churn_prob += 0.01
            
            # Simulate Churn Event
            is_churned = False
            if np.random.random() < churn_prob:
                is_churned = True
                cust['churned'] = True
                cust['churn_date'] = month_date
            
            # Add Row
            row = {
                'customer_id': cust['id'],
                'month': month_date,
                'customer_age': cust['age'],
                'customer_location': cust['location'],
                'customer_product': cust['product'],
                'customer_technology': cust['technology'],
                'network_supplier': cust['supplier'],
                'router_type': cust['router'],
                'contract_term': cust['contract_term'],
                'contract_status': status,
                'OOC_days': ooc_days,
                'tenure_days': cust['tenure_days_start'],
                'network_outage_seconds': int(outage_sec),
                'service_index': service_color,
                'customer_broadband_usage_last_30_days': int(broadband_usage_30),
                'customer_broadband_usage_last_60_days': int(broadband_usage_60),
                'customer_broadband_usage_last_90_days': int(broadband_usage_90),
                'customer_contact_last_30_days': contacts_30,
                'customer_contact_last_60_days': contacts_30, # Simplified
                'customer_contact_last_90_days': contacts_30, # Simplified
                'customer_monthly_charge': round(cust['base_monthly_charge'], 2),
                'churn_label': 1 if is_churned else 0
            }
            data_rows.append(row)
            
    df = pd.DataFrame(data_rows)
    print(f"Generated {len(df)} rows.")
    return df

if __name__ == "__main__":
    from pathlib import Path
    df = generate_telco_data()
    
    # Resolve path relative to this script (src/generate_data.py -> project_root/data)
    project_root = Path(__file__).resolve().parent.parent 
    output_dir = project_root / 'data'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / 'telco_customer_snapshots.csv'
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
