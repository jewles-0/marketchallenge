#!/usr/bin/env python3
"""Offline TSA confidence-cutoff audit. Run from the repository root; see README."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

NY = 'America/New_York'
CUTOFFS = (.90,.92,.94,.95,.96,.97,.98,.985,.99)
EPS = 1e-10

def stamp(x):
    return pd.to_datetime(x.map(lambda v: pd.to_datetime(v, utc=True, errors='coerce')), utc=True)

def noon(d):
    return pd.to_datetime(d + ' 12:00').dt.tz_localize(NY).dt.tz_convert('UTC')

def read_panel(args):
    h = pd.read_csv(args.history, dtype={'ticker':str, 'target_date':str})
    if h.ticker.duplicated().any():
        raise ValueError('Duplicate history ticker')
    h = h[h.result.isin(['yes','no'])].copy()
    h = h[['ticker','target_date','contract_type','event_ticker','result','close_time','settlement_ts']]
    d = pd.read_csv(args.daily, dtype={'date':str,'ticker':str})
    if d.duplicated(['ticker','date']).any():
        raise ValueError('Duplicate daily ticker/date')
    d = d.merge(h, on='ticker', how='left', validate='many_to_one', suffixes=('_cache',''))
    if d.target_date.isna().any() or (d.contract_type != 'daily').any() or (d.date != d.target_date).any():
        raise ValueError('Daily cache contains unmatched ticker, wrong series or target date')
    if 'result_cache' in d and (d.result_cache != d.result).any():
        raise ValueError('Daily cache/history outcome mismatch')
    d['observation_date'] = d.date
    d['age_minutes'] = pd.to_numeric(d.age_minutes, errors='coerce')
    w = pd.read_csv(args.weekly, dtype={'ticker':str})
    w = w[pd.to_numeric(w.entry_hour, errors='coerce') == 12].copy()
    if w.duplicated(['ticker','entry_day','entry_hour']).any():
        raise ValueError('Duplicate weekly quote key')
    w = w.merge(h, on='ticker', how='left', validate='many_to_one')
    if w.target_date.isna().any() or (w.contract_type != 'weekly').any():
        raise ValueError('Weekly cache contains unmatched or nonweekly ticker')
    day = pd.to_numeric(w.entry_day, errors='raise')
    if not day.isin(range(7)).all():
        raise ValueError('Weekly entry_day outside 0..6')
    w['observation_date'] = (pd.to_datetime(w.target_date) - pd.to_timedelta(6-day, unit='D')).dt.strftime('%Y-%m-%d')
    w['bid'], w['ask'] = w.yes_bid, w.yes_ask
    w['age_minutes'] = np.nan
    w['status'] = 'weekly_cache_age_unknown'
    columns = ['ticker','target_date','contract_type','event_ticker','result','close_time','settlement_ts','observation_date','bid','ask','age_minutes','status']
    x = pd.concat([d[columns],w[columns]],ignore_index=True)
    x['observation_ts'] = noon(x.observation_date)
    x['close_ts'] = stamp(x.close_time)
    x['settle_ts'] = stamp(x.settlement_ts)
    x['bid'] = pd.to_numeric(x.bid, errors='coerce')
    x['ask'] = pd.to_numeric(x.ask, errors='coerce')
    x['mid'] = (x.bid + x.ask)/2
    x['confidence'] = np.maximum(x.mid,1-x.mid)
    x['side'] = np.where(x.mid >= .5,'YES','NO')
    x['price'] = np.where(x.mid >= .5,x.ask,1-x.bid)
    x['win'] = ((x.mid >= .5) == (x.result == 'yes')).astype(int)
    x['valid_quote'] = x.bid.between(0,1) & x.ask.between(0,1) & (x.bid <= x.ask)
    x['interior'] = x.valid_quote & (x.bid>0) & (x.ask<1)
    x['buyable'] = x.valid_quote & (x.price>0) & (x.price<1)
    x['before_close'] = x.close_ts.notna() & (x.observation_ts < x.close_ts)
    x['spread'] = x.ask-x.bid
    # Exclude missing, API-error and closed rows even if an old cache happens to carry a price.
    x['received'] = (x.contract_type=='weekly') | (x.status=='received')
    return x

def choose(x, c):
    return (x[x.confidence > c+EPS].sort_values(['observation_ts','confidence','price','ticker'],ascending=[True,False,True,True])
            .drop_duplicates(['contract_type','event_ticker']))

def periods(x, series):
    if series=='daily':
        yield 'daily_2026_exploratory',x
    else:
        for name,lo,hi in [('weekly_2024_context','2024-06-02','2024-12-29'),('weekly_2025_validation','2024-12-30','2025-12-28'),('weekly_2026_evaluation','2025-12-29','2026-12-06')]:
            yield name,x[x.target_date.between(lo,hi)]
        yield 'weekly_all_descriptive',x

def summary(q, p, universe, c, label, variant):
    bad=q[q.win==0]; n=len(p)
    return dict(period=label,quote_filter=variant,threshold=c,eligible_quotes=len(q),wrong_quotes=len(bad),
        quote_error_rate=bad.shape[0]/len(q) if len(q) else np.nan,eligible_tickers=q.ticker.nunique(),wrong_tickers=bad.ticker.nunique(),
        eligible_events=q.event_ticker.nunique(),events_with_wrong_quote=bad.event_ticker.nunique(),total_events=universe.event_ticker.nunique(),
        selected_events=n,wrong_selections=int((1-p.win).sum()),selection_error_rate=(1-p.win).mean(),
        realized_raw_brier=((p.confidence-p.win)**2).mean(),realized_rounded_brier=(1-p.win).mean(),
        midpoint_assumed_expected_raw_brier=(p.confidence*(1-p.confidence)).mean(),
        midpoint_assumed_expected_rounded_brier=(1-p.confidence).mean(),
        mean_confidence=p.confidence.mean(),mean_price=p.price.mean(),
        historical_mean_pnl_one_contract=(p.win-p.price).mean(),
        historical_five_bet_bankroll_scaled=1000+5*(p.win-p.price).mean(),
        midpoint_assumed_five_bet_bankroll_scaled=1000+5*(p.confidence-p.price).mean(),
        iid_zero_error_upper95=(1-.05**(1/n)) if n and (p.win==1).all() else np.nan)

def window_rows(q, universe, c, label, variant, days):
    """Daily only. Ex-post settlement feasibility explicitly distinct from entry policy."""
    if universe.empty: return []
    first=pd.Timestamp(universe.target_date.min()); last=pd.Timestamp(universe.target_date.max())
    out=[]
    for start in pd.date_range(first,last-pd.Timedelta(days=days-1),freq='D'):
        stop=start+pd.Timedelta(days=days)
        start_utc=start.tz_localize(NY).tz_convert('UTC'); stop_utc=stop.tz_localize(NY).tz_convert('UTC')
        in_window=q[(q.observation_ts>=start_utc)&(q.observation_ts<stop_utc)]
        p=choose(in_window,c)
        known_settle=p.settle_ts.notna()
        settled=p[known_settle & (p.settle_ts<stop_utc)]
        # First five chronologically, without filtering by future actual settlement.
        five=p.head(5); complete=len(five)==5
        timely=complete and five.settle_ts.notna().all() and (five.settle_ts<stop_utc).all()
        out.append(dict(period=label,quote_filter=variant,threshold=c,window_days=days,start_date=start.strftime('%Y-%m-%d'),end_date=(stop-pd.Timedelta(days=1)).strftime('%Y-%m-%d'),eligible_events=len(p),eligible_events_settled_by_end_ex_post=len(settled),unknown_settlement_events=int((~known_settle).sum()),has_five_candidates=len(p)>=5,has_five_settled_candidates_ex_post=len(settled)>=5,first_five_all_settled_by_end=timely,
            first_five_rounded_brier=(1-five.win).mean() if timely else np.nan,
            first_five_raw_brier=((five.confidence-five.win)**2).mean() if timely else np.nan,
            first_five_bankroll=1000+(five.win-five.price).sum() if timely else np.nan,
            first_five_perfect=bool((five.win==1).all()) if timely else np.nan,
            midpoint_assumed_perfect_if_independent=five.confidence.prod() if timely else np.nan))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--daily',default='confidence_thresholds/daily_noon_quotes.csv')
    ap.add_argument('--weekly',default='kalshi_entry_prices.csv')
    ap.add_argument('--history',default='kalshi_history.csv')
    ap.add_argument('--out',default='confidence_thresholds/results')
    args=ap.parse_args(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    x=read_panel(args); totals=[]; selected=[]; failures=[]; windows=[]; coverage=[]
    for series in ['daily','weekly']:
        full=x[x.contract_type==series].copy()
        for label,u in periods(full,series):
            variants=[('interior_age_unknown',u.interior)] if series=='weekly' else [('interior_age60',u.interior & u.age_minutes.between(0,60)),('interior_age120',u.interior & u.age_minutes.between(0,120)),('buyable_age120',u.buyable & u.age_minutes.between(0,120))]
            for variant,mask in variants:
                a=u[mask & u.before_close & u.received].copy()
                coverage.append(dict(period=label,quote_filter=variant,rows=len(u),events=u.event_ticker.nunique(),valid_two_sided=int(u.valid_quote.sum()),interior=int(u.interior.sum()),eligible=len(a),eligible_events=a.event_ticker.nunique(),missing_or_invalid=int((~u.valid_quote).sum()),unknown_close=int(u.close_ts.isna().sum()),at_or_after_close=int((u.close_ts.notna()&~u.before_close).sum()),unknown_age=int(u.age_minutes.isna().sum()),api_errors=int(u.status.astype(str).str.startswith('API error').sum())))
                for c in CUTOFFS:
                    q=a[a.confidence>c+EPS]; p=choose(a,c)
                    totals.append(summary(q,p,u,c,label,variant))
                    selected.append(p.assign(period=label,quote_filter=variant,threshold=c))
                    failures.append(q[q.win==0].assign(period=label,quote_filter=variant,threshold=c))
                    if series=='daily':
                        for days in (14,15): windows.extend(window_rows(a,u,c,label,variant,days))
    s=pd.DataFrame(totals); s.to_csv(out/'threshold_summary.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'data_quality.csv',index=False)
    pd.concat(selected,ignore_index=True).to_csv(out/'selected_events.csv',index=False)
    pd.concat(failures,ignore_index=True).to_csv(out/'wrong_quotes.csv',index=False)
    win=pd.DataFrame(windows); win.to_csv(out/'daily_windows.csv',index=False)
    if not win.empty:
        ws=win.groupby(['quote_filter','threshold','window_days'],as_index=False).agg(windows=('start_date','size'),windows_with_five_candidates=('has_five_candidates','sum'),windows_with_five_settled_ex_post=('has_five_settled_candidates_ex_post','sum'),completed_first_five=('first_five_all_settled_by_end','sum'),perfect_completed=('first_five_perfect',lambda v: sum(z==True for z in v)),mean_realized_brier=('first_five_rounded_brier','mean'),mean_raw_brier=('first_five_raw_brier','mean'),mean_bankroll=('first_five_bankroll','mean'))
        ws.to_csv(out/'daily_window_summary.csv',index=False)
        print('\nDAILY WINDOWS (120-minute, 15 calendar dates)')
        print(ws[(ws.quote_filter=='interior_age120')&(ws.window_days==15)].to_string(index=False))
    files={k:{'path':str(getattr(args,k)),'sha256':hashlib.sha256(Path(getattr(args,k)).read_bytes()).hexdigest()} for k in ['daily','weekly','history']}
    (out/'provenance.json').write_text(json.dumps({'inputs':files,'thresholds':CUTOFFS,'primary_previously_proposed_threshold':.96,'window_days':[14,15],'python_note':'offline; historical quote ages do not verify order freshness'},indent=2)+'\n')
    cols=['threshold','eligible_quotes','wrong_quotes','selected_events','wrong_selections','realized_rounded_brier','realized_raw_brier','historical_five_bet_bankroll_scaled']
    for label,variant in [('daily_2026_exploratory','interior_age60'),('daily_2026_exploratory','interior_age120'),('weekly_2025_validation','interior_age_unknown'),('weekly_2026_evaluation','interior_age_unknown')]:
        print('\n'+label+' / '+variant); print(s[(s.period==label)&(s.quote_filter==variant)][cols].round(5).to_string(index=False))
    print('\nWrote results to',out)

if __name__=='__main__': main()
