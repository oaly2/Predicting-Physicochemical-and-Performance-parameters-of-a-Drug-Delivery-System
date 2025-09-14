import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('../Data/Drug Dataset - Cleaned & Encoded.csv')

# Define label columns
labels = [
    "Drug loading (EE%)", 
    "Vesicular  Size (nm)", 
    "Vesicles zeta potential (mV)", 
    "Drug released percentage"
]

# Define a function to prepare data for a specific label
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def prepare_data_for_label(df, label_column):
    # Drop rows where the target label has missing values
    df_cleaned = df.dropna(subset=[label_column])

    # Separate features and target label
    X = df_cleaned.drop(columns=labels)  # Drop all label columns
    y = df_cleaned[label_column]         # Select the specific label column as target

    # Identify numerical columns and exclude 'Cholesterol'
    numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns
    numerical_columns = numerical_columns.difference(['Cholesterol'])

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Standardize only numerical columns
    scaler = StandardScaler()
    X_train[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test[numerical_columns] = scaler.transform(X_test[numerical_columns])

    return X_train, X_test, y_train, y_test

results = []

# Prepare data for each label and train the model
for label in labels:
    # Prepare the data
    X_train, X_test, y_train, y_test = prepare_data_for_label(df, label)
    
    # Train the model
    model = LinearRegression()
    model.fit(X=X_train, y=y_train)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate error metrics
    mae = mean_absolute_error(y_test, y_test_pred)
    mse = mean_squared_error(y_train, y_train_pred)
    mse = mean_squared_error(y_test, y_test_pred)
    r2 = r2_score(y_test, y_test_pred)

    results.append({
        "Label": label,
        "Intercept": model.intercept_,
        "MAE": mae,
        "MSE": mse,
        "R^2 Score": r2
    })

    results_df = pd.DataFrame(results)
    results_df.to_csv('Plots/Regression Results.csv', index=False)

    # Get coefficients and sort by importance
    coefficients = model.coef_
    feature_importances = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': np.abs(coefficients)  # Use absolute values for importance
    }).sort_values(by='Importance', ascending=False)

    # Plot feature importances
    plt.figure(figsize=(10, 6))
    plt.barh(
        feature_importances['Feature'],
        feature_importances['Importance'],
        color='skyblue',
        edgecolor='k',
        align='center'
    )
    plt.xlabel('Absolute Coefficient Value')
    plt.ylabel('Features')
    plt.title(f'Feature Importance for {label} (Linear Regression)')
    plt.gca().invert_yaxis()  # Invert y-axis for better readability
    plt.tight_layout()
    plt.show()

    # Plot residuals
    residuals = y_test - y_test_pred
    plt.scatter(y_test_pred, residuals, alpha=0.6, edgecolors="k")
    plt.axhline(y=0, color='r', linestyle='--', label='Zero Error')
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title(f"Residual Plot for {label} (Linear Regression)")
    plt.legend()
    plt.show()

    # Plot predictions vs actual values
    plt.scatter(y_test, y_test_pred, alpha=0.6, edgecolors="k", label="Predictions")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label="Perfect Fit")
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"Predicted vs Actual Values for {label} (Linear Regression)")
    plt.legend()

    plt.tight_layout()
    plt.show()