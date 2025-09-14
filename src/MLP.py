import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV

# Load the dataset
df = pd.read_csv('../Data/Drug Dataset - Cleaned & Encoded.csv')

# Define label columns
labels = [
    "Drug loading (EE%)", 
    "Vesicular  Size (nm)", 
    "Vesicles zeta potential (mV)", 
    "Drug released percentage"
]

# Function to prepare data for a specific label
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

# Hyperparameter grid for MLP
param_grid = {
    'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 100), (150, 100, 50)],
    'activation': ['relu', 'tanh', 'logistic'],
    'solver': ['adam', 'sgd'],
    'alpha': [0.0001, 0.001, 0.01],  # L2 penalty
    'learning_rate': ['constant', 'adaptive'],
    'max_iter': [500]  # keep fixed to ensure convergence
}

# Loop through each label
for label in labels:
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data_for_label(df, label)

    # Perform Grid Search
    grid_search = GridSearchCV(
        estimator=MLPRegressor(random_state=42),
        param_grid=param_grid,
        scoring='neg_mean_squared_error',
        cv=5,
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    # Best parameters and model
    best_params = grid_search.best_params_
    model = grid_search.best_estimator_

    # Train the best model on the full training data
    model.fit(X_train, y_train)

    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_test_pred)
    mse = mean_squared_error(y_test, y_test_pred)
    r2_test = r2_score(y_test, y_test_pred)

    results.append({
        "Label": label,
        "Best Params": best_params,
        "MAE": mae,
        "MSE": mse,
        "R^2 Score": r2_test,
    })

    # Convert results to DataFrame
    results_df = pd.DataFrame(results)

    # Residual plot
    residuals = y_test - y_test_pred
    plt.figure(figsize=(6, 4))
    plt.scatter(y_test_pred, residuals, alpha=0.6, edgecolors="k")
    plt.axhline(y=0, color='r', linestyle='--', label='Zero Error')
    plt.xlabel("Predicted Values")
    plt.ylabel("Residuals")
    plt.title(f"Residual Plot for {label} (MLP)")

    plt.legend()
    plt.show()

    # Plot predictions vs actual values
    plt.figure(figsize=(6, 4))
    plt.scatter(y_test, y_test_pred, alpha=0.6, edgecolors="k", label="Predictions")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label="Perfect Fit")
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"Predicted vs Actual for {label} (MLP)")
    plt.legend()

    plt.tight_layout()
    plt.show()


results_df = pd.DataFrame(results)
