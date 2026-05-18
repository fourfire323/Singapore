import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

def train_models(df, model_name):
    features = ['floor_area_sqm', 'storey_mid', 'remaining_years',
                'age', 'flat_type_code', 'year', 'latitude', 'longitude']
    train = df[df['year'] <= 2023]
    test = df[df['year'] >= 2024]
    
    X_train, y_train = train[features], train['unit_price']
    X_test, y_test = test[features], test['unit_price']
    
    if model_name == "线性回归":
        model = LinearRegression()
    elif model_name == "梯度提升树":
        model = GradientBoostingRegressor(random_state=42)
    else:
        model = RandomForestRegressor(random_state=42)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    metrics = {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": mean_squared_error(y_test, y_pred)**0.5,
        "r2": r2_score(y_test, y_pred)
    }
    return model, X_test, y_test, y_pred, metrics

def predict_price(model, area, ftype, storey, lease, town, town_loc):
    type_map = {"3 ROOM":1, "4 ROOM":2, "5 ROOM":3, "EXECUTIVE":4}
    lat = town_loc[town_loc['town']==town]['latitude'].values[0]
    lng = town_loc[town_loc['town']==town]['longitude'].values[0]
    x = [[area, storey, lease, 2025-1990, type_map[ftype], 2025, lat, lng]]
    return model.predict(x)[0]