"""
Generates a realistic synthetic Employee Attrition dataset,
structured like the well-known IBM HR Analytics Attrition dataset.
Use this if you don't have a real dataset from Thiranex yet.
If they DID give you a CSV, skip this file and just point
employee_attrition_prediction.py at their file instead.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 1470  # same size as the real IBM dataset

age = np.random.randint(18, 60, n)
monthly_income = np.random.randint(1000, 20000, n)
distance_from_home = np.random.randint(1, 30, n)
years_at_company = np.random.randint(0, 25, n)
job_satisfaction = np.random.randint(1, 5, n)          # 1=Low ... 4=Very High
environment_satisfaction = np.random.randint(1, 5, n)
work_life_balance = np.random.randint(1, 5, n)
overtime = np.random.choice(['Yes', 'No'], n, p=[0.3, 0.7])
job_level = np.random.randint(1, 5, n)
num_companies_worked = np.random.randint(0, 9, n)
training_times_last_year = np.random.randint(0, 6, n)
percent_salary_hike = np.random.randint(11, 25, n)
total_working_years = np.clip(years_at_company + np.random.randint(0, 10, n), 0, 40)
department = np.random.choice(['Sales', 'Research & Development', 'Human Resources'], n, p=[0.3, 0.6, 0.1])
job_role = np.random.choice(
    ['Sales Executive', 'Research Scientist', 'Laboratory Technician',
     'Manufacturing Director', 'Healthcare Representative', 'Manager',
     'Sales Representative', 'Research Director', 'Human Resources'], n)
marital_status = np.random.choice(['Single', 'Married', 'Divorced'], n, p=[0.32, 0.46, 0.22])
gender = np.random.choice(['Male', 'Female'], n)
business_travel = np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], n, p=[0.6, 0.25, 0.15])

# Build attrition probability from realistic risk factors (this is what makes the
# dataset "learnable" -- real HR attrition has similar drivers)
risk = (
    (overtime == 'Yes') * 0.9
    + (job_satisfaction == 1) * 0.6
    + (environment_satisfaction == 1) * 0.4
    + (work_life_balance == 1) * 0.5
    + (marital_status == 'Single') * 0.35
    + (monthly_income < 3000) * 0.5
    + (years_at_company < 2) * 0.4
    + (distance_from_home > 20) * 0.3
    + (business_travel == 'Travel_Frequently') * 0.3
    + (job_level == 1) * 0.3
    - (job_level >= 3) * 0.3
    - (years_at_company > 10) * 0.4
)
prob = 1 / (1 + np.exp(-(risk - 1.8)))  # squash to 0-1, centered so ~16% attrition
attrition = np.random.binomial(1, prob)

df = pd.DataFrame({
    'Age': age,
    'Attrition': np.where(attrition == 1, 'Yes', 'No'),
    'BusinessTravel': business_travel,
    'Department': department,
    'DistanceFromHome': distance_from_home,
    'EnvironmentSatisfaction': environment_satisfaction,
    'Gender': gender,
    'JobLevel': job_level,
    'JobRole': job_role,
    'JobSatisfaction': job_satisfaction,
    'MaritalStatus': marital_status,
    'MonthlyIncome': monthly_income,
    'NumCompaniesWorked': num_companies_worked,
    'OverTime': overtime,
    'PercentSalaryHike': percent_salary_hike,
    'TotalWorkingYears': total_working_years,
    'TrainingTimesLastYear': training_times_last_year,
    'WorkLifeBalance': work_life_balance,
    'YearsAtCompany': years_at_company,
})

df.to_csv('HR_Attrition.csv', index=False)
print("Saved HR_Attrition.csv with shape:", df.shape)
print(df['Attrition'].value_counts(normalize=True))
