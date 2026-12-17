"""Headless figures from episode summaries. Blank cells indicate missing data."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

COLORS = ('#777777', '#2a9d8f', '#457b9d', '#e76f51', '#e9c46a', '#9b5de5')

PALETTE = {
    'straight': '#79bccc', 'sweeper': '#287b5a', 'hairpin': '#ad352f',
    'chicane': '#e1ac36', 's_curve': '#7655a3',
    'slight_left': '#86a5ef', 'slight_right': '#eda3bc', 'left': '#3371c4', 'right': '#d44d92',
    'hard_left': '#243878', 'hard_right': '#8e184a', 'other': '#919ba5', 'unknown': '#dedede',
}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'svg.fonttype':'none','axes.titlelocation':'left','axes.titleweight':'bold'})


def save(fig, output, name):
    fig.savefig(output/f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def trajectory_svg(trace, path):
    if not trace:
        raise ValueError('Enable hierarchical.record_trajectory for this evaluation')
    fig, ax = plt.subplots(layout='constrained')
    xy = np.array([(r['x'], r['y']) for r in trace])
    colors = [COLORS[r['skill'] % len(COLORS)] for r in trace]
    ax.add_collection(LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), colors=colors[1:]))
    ax.scatter(*xy[[r['switched'] for r in trace]].T, color='black', s=12)
    ax.set_aspect('equal')
    ax.autoscale()
    save(fig, path.parent, path.stem)


def composition_svgs(hierarchy, output, suffix, layer):
    macros = hierarchy.get('composition_trajectory')
    names = [entry['name'] for entry in hierarchy.get('skills', [])]
    if not macros or not names:
        return
    title = hierarchy.get('backend') or 'shared_residual'
    if layer is not None:
        title += f' · layer {layer}'
    fig, ax = plt.subplots(layout='constrained')
    x = [r[f'{side}_forward_centerline_progress_m'] for r in macros for side in ('start', 'end')]
    for i, name in enumerate(names):
        ax.plot(x, np.repeat([r['coefficients'][i] for r in macros], 2), label=name, color=COLORS[i % len(COLORS)])
    ax.set(title=title, xlabel='Forward centerline progress (m)', ylabel='Executed coefficient')
    ax.legend(ncol=3)
    save(fig, output, 'composition_progress_'+suffix)
    if trace := hierarchy.get('trajectory'):
        rows = (len(names)+2)//3
        fig, axes = plt.subplots(rows, 3, squeeze=False, layout='constrained', figsize=(9, rows*3))
        fig.suptitle(title)
        vectors = {r['hl_decision_index']: r['coefficients'] for r in macros}
        valid = [r for r in trace if r.get('hl_decision_index') in vectors]
        for i, ax in enumerate(axes.flat):
            if i >= len(names):
                ax.remove()
                continue
            v = [vectors[r['hl_decision_index']][i] for r in valid]
            ax.scatter([r['x'] for r in valid], [r['y'] for r in valid], c=v, s=5, cmap='RdBu', vmin=-1, vmax=1)
            ax.set(title=names[i], aspect='equal')
        save(fig, output, 'composition_track_'+suffix)


def composition_heatmaps(output, name, title, rows, row_key, column_key, value_key):
    data = pd.DataFrame(rows)
    if data.empty:
        return
    keys = [k for k in ('method', 'distribution', 'layer') if k in data and k != row_key]
    for i, (labels, frame) in enumerate(data.groupby(keys, sort=False, dropna=False)):
        label = ' · '.join([title, *(str(x) for x in labels if pd.notna(x))])
        heat(output, f'{name}_{i}', frame, row_key, column_key, {value_key: label})


def spatial(output, identity, data, track, names, layers):
    stem = 'spatial_'+identity['episode'].replace('/','_')
    s, xy, labels = data['arc'], data['xy'], data['feature']
    composition = data.get('coefficients')
    fig = plt.figure(figsize=(10,7 if composition is None else 9),layout='constrained')
    grid = fig.add_gridspec(4 if composition is not None else 3,2,
                            height_ratios=[4,1,1.4]+([2] if composition is not None else []))
    left = fig.add_subplot(grid[0,0])
    right = fig.add_subplot(grid[0,1],sharex=left,sharey=left)
    pts = np.vstack([track.points,track.points[0]])
    edges = np.stack([pts[:-1],pts[1:]],axis=1)
    starts = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))[:-1]]
    colors = [PALETTE.get(track.lookup(x)['feature'], '#919ba5') for x in starts]
    left.add_collection(LineCollection(edges,colors=colors,linewidths=3))
    left.autoscale()
    left.set_title('Measured geometry')
    present_features = {row['type'] for row in track.segments}.union(labels)
    left.legend(handles=[Patch(color=PALETTE.get(f, '#919ba5'),label=f.replace('_', ' ')) for f in sorted(present_features)],
                ncol=3,fontsize=7,loc='upper center',
                bbox_to_anchor=(.5,-.2),frameon=False)
    right.plot(*pts.T,color='#d3d8df',lw=2)
    routed = 'choice' in data
    right.set_title('Dominant adapter' if composition is not None else 'Executed trajectory')
    col = [COLORS[i%len(COLORS)] for i in data['choice']] if routed else '#12668d'
    right.scatter(*xy.T,c=col,s=7)
    if routed:
        right.scatter(*xy[data['switch']].T,marker='o',facecolors='none',edgecolors='black',s=38)
        right.legend(handles=[Patch(color=COLORS[i%len(COLORS)],label=n) for i,n in enumerate(names)],
                     ncol=3,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.2),frameon=False)
    right.scatter(*data['contact_xy'][data['collision']].T,marker='x',color='#b40019',s=70)
    for ax in (left,right):
        ax.set_aspect('equal', adjustable='box')
        ax.set(xlabel='x (m)',ylabel='y (m)')
    strip = fig.add_subplot(grid[1,:])
    strip.scatter(s,np.ones(len(s)),c=[PALETTE.get(f, '#919ba5') for f in labels],s=30,marker='s')
    strip.scatter(s,np.zeros(len(s)),c=col,s=30,marker='s')
    strip.set(yticks=[0,1],yticklabels=['Routing' if routed else 'PPO','Geometry'],ylim=(-.6,1.6))
    axis = fig.add_subplot(grid[2,:],sharex=strip)
    k = data.get('k')
    axis.step(s,k if k is not None else data['speed'],where='post',color='#17496a')
    axis.set_ylabel('Executed K (steps)' if k is not None else 'Speed (m/s)')
    table = pd.DataFrame({k:v for k,v in data.items() if v.ndim==1})
    table['x_m'],table['y_m'] = xy.T
    table['end_x_m'],table['end_y_m'] = data['contact_xy'].T
    if composition is not None:
        axis = fig.add_subplot(grid[3,:],sharex=strip)
        for j,layer in enumerate(layers or ['global']):
            for i,name in enumerate(names):
                label = f'{layer}/{name}'
                table[label] = composition[:,j,i]
                axis.step(s,table[label],where='post',label=label,color=COLORS[i%len(COLORS)],
                          ls=['-','--',':','-.'][j%4])
        axis.set_ylabel('Executed coefficient')
        axis.legend(ncol=4,fontsize=7,frameon=False)
    axis.set_xlabel('Unwrapped centerline position (m)')
    fig.suptitle(f"{identity['map']}   /   {identity['policy']}   /   {identity['mode']}     ○ switch    × collision")
    save(fig,output,stem)
    return stem, table


def heat(output, stem, frame, row, col, metrics, n=None):
    panels = [(key,label) for key,label in metrics.items() if key in frame and frame[key].notna().any()]
    if not panels:
        return
    # Bound raster size for large sweeps, keeping every row in the CSV.
    rows = frame[row].unique()
    if len(rows)>36:
        for i in range(0,len(rows),36):
            heat(output, f'{stem}_{i//36+1}',frame[frame[row].isin(rows[i:i+36])],row,col,metrics,n)
        return
    width = max(6.8, frame[col].nunique()*.82+3, frame[row].str.len().max()*.08+5)
    columns = 2 if len(panels)>=3 and width<12 else 1
    height = (len(panels)+columns-1)//columns
    fig, axes = plt.subplots(height,columns,squeeze=False,layout='constrained',
        figsize=(width*columns,(2.1+.36*frame[row].nunique())*height))
    for unused in axes.flat[len(panels):]:
        unused.remove()
    for ax,(key,label) in zip(axes.flat,panels):
        table = frame.pivot(index=row,columns=col,values=key)
        if table.empty:
            continue
        values = table.to_numpy(float,na_value=np.nan)
        signed = np.nanmin(values)<0 or 'difference' in stem
        bound = np.nanmax(abs(values)) or 1.
        limits = dict(vmin=-bound,vmax=bound) if signed else dict(vmin=0,vmax=max(bound,1) if 'fraction' in label else bound or 1)
        im = ax.imshow(values,aspect='auto',cmap='RdBu_r' if signed else 'YlGnBu',**limits)
        ax.set_facecolor('#edf0f4')
        ax.set_xticks(range(len(table.columns)),table.columns,rotation=30,ha='right')
        ax.set_yticks(range(len(table)),table.index)
        ax.set_title(label)
        fig.colorbar(im,ax=ax,shrink=.78)
        sample_key = key+'_n' if key+'_n' in frame else n
        counts = frame.pivot(index=row,columns=col,values=sample_key) if sample_key else None
        if values.size<=400:
            for (i,j),v in np.ndenumerate(values):
                if not np.isfinite(v):
                    continue
                color = 'white' if abs(v)>.63*limits['vmax'] else '#142337'
                text = f'{v:.3g}'
                if sample_key:
                    text += f'\nn={counts.loc[table.index[i],table.columns[j]]:.0f}'
                ax.text(j,i,text,ha='center',va='center',fontsize=7,color=color)
    save(fig,output,stem)


def map_figures(output, tables):
    maps = tables['maps']
    if maps.empty:
        return
    maps = maps.sort_values(['domain','split','map'])
    segments = tables['segments']
    labels = sorted(set(segments.get('type', ())) | ({'unknown'} if 'unknown' in maps else set()))
    maps[labels] = maps[labels].fillna(0.)
    frame = maps.melt(id_vars=['map'],value_vars=labels,var_name='feature',value_name='percent')
    heat(output,'map_features',frame,'map','feature',{'percent':'Centerline coverage (%)'})
    fig, ax = plt.subplots(figsize=(9,2+len(maps)*.32),layout='constrained')
    maps.set_index('map')[labels].plot.barh(stacked=True,ax=ax,color=[PALETTE.get(f, '#919ba5') for f in labels],width=.8)
    ax.set(xlabel='Centerline coverage (%)',ylabel='')
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
    save(fig,output,'map_coverage')
    grouped = maps.groupby(['domain','split'])
    tables['map_groups'] = grouped.mean(numeric_only=True).join(grouped.size().rename('maps')).reset_index()
    seg = tables['segments']
    if not seg.empty:
        fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
        seg.boxplot(column='severity',by='type',ax=axes[0],grid=False,rot=25)
        fig.suptitle('')
        axes[0].set(title='Segment severity',xlabel='',ylabel='RMS curvature (1/m)')
        for domain,g in maps.groupby('domain'):
            axes[1].scatter(g.length_m,g.transitions_per_100_m,label=domain)
        axes[1].set(title='Track complexity',xlabel='Length (m)',ylabel='Transitions per 100 m')
        axes[1].legend(frameon=False)
        save(fig,output,'track_statistics')


def figures(output, tables):
    map_figures(output,tables)
    for mode,episodes in tables['episodes'].groupby('mode') if not tables['episodes'].empty else []:
        def subset(key):
            df = tables[key]
            return df[df['mode']==mode] if not df.empty else df
        def panel(key,frame,row,col,labels,n=None):
            if not frame.empty:
                tables[mode+'_'+key] = frame
                heat(output,mode+'_'+key,frame,row,col,labels,n)
        lap = mode=='lap'
        by = 'map' if lap else 'feature'
        metrics = {'completion':'Completion fraction','lap_time_s':'Lap time on successful laps (s)'} if lap else {
            'traversal_success':'Traversal success fraction, including approach failures',
            'conditional_success':'Traversal success fraction after entry',
            'post_exit_success':'Success through exit buffer (fraction)'}
        metrics.update(progress='Normalized progress',collision='Episodes with a collision (fraction)')
        if 'no_progress' in episodes:
            metrics.update(timeout='Timeout fraction', no_progress='No-progress termination fraction')
        cols = dict(metrics)
        if not lap:
            cols.update(traversal_time_s='Traversal time (s)', entry_speed_m_s='Entry speed (m/s)',exit_speed_m_s='Exit speed (m/s)')
        g = episodes.groupby(['policy',by])
        means = g[list(cols)].mean().join(g.size().rename('trials')).reset_index()
        for k in cols:
            means[k+'_n'] = g[k].count().to_numpy()
        panel('outcomes',means,'policy',by,cols,'trials')
        panel('contacts',subset('collision_rates'),'policy','map',{'collisions_per_km':'Collision onsets per km'},'episodes')
        visits = subset('visits')
        if not visits.empty:
            cols = dict(mean_speed_m_s='Mean visit speed (m/s)',entry_speed_m_s='Entry speed (m/s)',
                        exit_speed_m_s='Exit speed (m/s)',mean_abs_lateral_m='Mean absolute lateral deviation (m)')
            g = visits.groupby(['policy','feature'])
            means = g[list(cols)].mean().join(g[list(cols)].count().add_suffix('_n')).join(g.size().rename('visits'))
            panel('driving',means.reset_index(),'policy','feature',cols,'visits')
        if not lap:
            valid = episodes.dropna(subset=['severity'])
            fig,ax = plt.subplots(figsize=(7,4),layout='constrained')
            order = list(episodes.policy.unique())
            if not tables['utilization'].empty:
                order = list(tables['utilization'].adapter.unique()) + order
            for policy,g in valid.groupby('policy'):
                ax.scatter(g.severity,g.progress,label=policy,alpha=.7,color=COLORS[order.index(policy)%len(COLORS)])
            ax.set(xlabel='Segment severity (1/m)',ylabel='Fraction traversed',title='Target progress by severity')
            ax.legend(frameon=False,bbox_to_anchor=(1,1))
            save(fig,output,'segment_severity')
        usage = subset('utilization')
        if usage.empty:
            continue
        columns = ['decisions','active_decisions','steps','active_steps','forward_m','active_m',
                   'collisions','active_collisions','switches_before_contact']
        g = usage.groupby(['policy','feature','adapter'])[columns].sum(min_count=1).reset_index()
        cols = {}
        for num,den in [('active_decisions','decisions'),('active_steps','steps'),('active_m','forward_m'),
                        ('active_collisions','collisions')]:
            if num in g:
                g[num+'_fraction'] = g[num]/g[den].replace(0,np.nan)
                cols[num+'_fraction'] = 'Adapter activity · fraction of '+den.replace('_',' ')
        g['route'] = g.policy+' / '+g.adapter
        panel('activity',g[g.feature!='all'],'route','feature',cols)
        tables[mode+'_weighting'] = g[g.feature=='all']
        panel('utilization',g[g.feature=='all'],'policy','adapter',cols)
        c = subset('coefficients')
        if not c.empty:
            g = c.groupby(['policy','feature','adapter','layer'])[['steps','coefficient_sum','absolute_sum']].sum().reset_index()
            g['mean'] = g.coefficient_sum/g.steps
            g['abs_mean'] = g.absolute_sum/g.steps
            g['route'] = g.policy+' / '+g.layer.astype(str)+' / '+g.adapter
            panel('composition',g[g.feature!='all'],'route','feature',{'mean':'Mean executed coefficient','abs_mean':'Mean absolute coefficient'})
            g = subset('coactivation').groupby(['policy','layer','adapter','partner'])[['count','decisions']].sum().reset_index()
            g['fraction'] = g['count']/g.decisions
            g['route'] = g.policy+' / '+g.layer.astype(str)+' / '+g.adapter
            panel('coactive',g,'route','partner',{'fraction':'Coactivation fraction'})
        d = subset('durations')
        if not d.empty:
            g = d.groupby(['policy','feature','requested','executed'],dropna=False).decisions.sum().reset_index()
            tables[mode+'_k_histogram'] = g.groupby(['policy','requested','executed'],dropna=False).decisions.sum().reset_index()
            g['route'] = g.policy+' / K='+g.requested.astype(str)+' → '+g.executed.astype(str)
            panel('duration',g,'route','feature',{'decisions':'Requested → executed K (decisions)'})
            g = subset('switching').groupby(['policy','map']).agg(switches=('switches','sum'),
                decisions=('decisions','sum'),forward_m=('forward_m','sum'), episodes=('episode','size'),
                selection_entropy_nats=('selection_entropy_nats','mean')).reset_index()
            g['frequency'] = g.switches/(g.decisions-g.episodes).replace(0,np.nan)
            g['per_100m'] = 100*g.switches/g.forward_m.replace(0,np.nan)
            panel('switches',g,'policy','map',dict(frequency='Switch fraction',per_100m='Switches per 100 m',
                                                   selection_entropy_nats='Empirical selection entropy (nats)'))
        a = subset('anticipation')
        if not a.empty:
            stats = a.groupby(['policy','adapter','feature'])
            cols = ['lead_m','lead_s','delay_s','delay_m','active_fraction']
            g = stats[cols].mean().join(stats[cols].count().add_suffix('_n')).reset_index()
            g['route'] = g.policy+' / '+g.adapter
            panel('timing',g,'route','feature',dict(lead_m='Activation lead (m)',delay_s='Activation delay (s)',
                                                    active_fraction='Mean active fraction of observed visit'))
