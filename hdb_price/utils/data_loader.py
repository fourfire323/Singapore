import pandas as pd
import os

def load_all_data():
    base = "data/"
    df = pd.read_csv(os.path.join(base, "hdb_resale.csv"))
    town = pd.read_csv(os.path.join(base, "town_locations.csv"))
    mrt = pd.read_csv(os.path.join(base, "mrt_stations.csv"))
    schools = pd.read_csv(os.path.join(base, "schools.csv"))
    return df, town, mrt, schools