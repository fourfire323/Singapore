import pandas as pd

def create_features(df):
    # 年份
    df['year'] = pd.to_datetime(df['month']).dt.year
    # 单价
    df['unit_price'] = df['resale_price'] / df['floor_area_sqm']
    # 楼层中位数
    df['storey_mid'] = df['storey_range'].apply(
        lambda x: (int(x.split()[0]) + int(x.split()[2])) / 2
    )
    # 剩余租约（年）
    df['remaining_years'] = df['remaining_lease'].apply(
        lambda x: int(x.split()[0]) if pd.notna(x) else None
    )
    # 房龄
    df['age'] = 2025 - df['lease_commence_date']
    # 房型编码
    type_map = {"3 ROOM":1, "4 ROOM":2, "5 ROOM":3, "EXECUTIVE":4}
    df['flat_type_code'] = df['flat_type'].map(type_map)
    return df.dropna()