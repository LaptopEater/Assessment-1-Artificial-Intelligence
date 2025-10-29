import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv('ArtificialIntelligence-Assessment.py//loan_approval.csv')


def check_loan_bot1(row):
    if row['income'] > 50000 and row['credit_score'] > 400:
        return 1
    return 0


def check_loan_bot2(row):
    if row['loan_amount'] < 50000 and row['years_employed'] > 2:
        return 1
    return 0

df['bot1_pred'] = df.apply(check_loan_bot1, axis=1)
df['bot2_pred'] = df.apply(check_loan_bot2, axis=1)

df['loan_approved_int'] = df['loan_approved'].astype(int)


accuracy_1 = accuracy_score(df['loan_approved_int'], df['bot1_pred'])
precision_1 = precision_score(df['loan_approved_int'], df['bot1_pred'])
recall_1 = recall_score(df['loan_approved_int'], df['bot1_pred'])
f1_1 = f1_score(df['loan_approved_int'], df['bot1_pred'])

print('Bot 1 Loan Approval:')
print(f'Accuracy: {accuracy_1:.4f}')
print(f'Precision: {precision_1:.4f}')
print(f'Recall: {recall_1:.4f}')
print(f'F1 Score: {f1_1:.4f}\n')


accuracy_2 = accuracy_score(df['loan_approved_int'], df['bot2_pred'])
precision_2 = precision_score(df['loan_approved_int'], df['bot2_pred'])
recall_2 = recall_score(df['loan_approved_int'], df['bot2_pred'])
f1_2 = f1_score(df['loan_approved_int'], df['bot2_pred'])

print('Bot 2 Loan Approval:')
print(f'Accuracy: {accuracy_2:.4f}')
print(f'Precision: {precision_2:.4f}')
print(f'Recall: {recall_2:.4f}')
print(f'F1 Score: {f1_2:.4f}')
