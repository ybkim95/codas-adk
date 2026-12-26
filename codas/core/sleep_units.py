"""Fail closed on mismatched Fitbit summaries. Units in minutes are not enough."""
from math import isfinite
FIELDS={'main_log':('minute_asleep','minute_in_bed'),'daily':('total_minute_asleep','total_time_in_bed')}
def validate_sleep_fields(asleep,bed,*,unit,compare_clock):
    if type(compare_clock) is not bool or unit not in FIELDS or FIELDS[unit]!=(asleep,bed):
        raise ValueError('unknown or mixed sleep aggregation')
    if compare_clock and unit!='main_log':raise ValueError('cannot compare a daily total with one interval')
    return True
def main_quality(r):
    """One main record per source/date required upstream. Agreement alone cannot prove log identity."""
    validate_sleep_fields('minute_asleep','minute_in_bed',unit='main_log',compare_clock=True)
    sl,bed,start,end=(r[k] for k in ['sl','bed','onset','finish'])
    if not all(type(x) in (float,int) and isfinite(x) for x in [sl,bed,start,end]):return 'missing'
    if not 60<=sl<=900 or not sl<=bed<=960:return 'duration'
    if end<60:return 'early'
    if end>840:return 'late'
    if not -600<=start<=360:return 'onset'
    if abs(end-start-bed)>5:return 'length'
    return 'valid'
