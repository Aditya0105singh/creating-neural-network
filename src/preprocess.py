import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path):
    """
    Load and preprocess the Iris dataset.
    
    Args:
        path (str): Path to the CSV file
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    df = pd.read_csv(path)

    X = df.drop('species', axis=1)
    y = df['species'].astype('category').cat.codes

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test
