from math import radians, sin, cos, sqrt, atan2

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

def get_nearby_mrt(town_lat, town_lng, mrt_df):
    mrt_df['dist'] = mrt_df.apply(
        lambda r: haversine(town_lat, town_lng, r.latitude, r.longitude), axis=1
    )
    return mrt_df.nsmallest(1, 'dist')['dist'].values[0]