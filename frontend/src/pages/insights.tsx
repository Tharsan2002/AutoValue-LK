import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Database, Filter, Layers3, TrendingUp } from 'lucide-react'
import { api, date, label, modelName, money, number, unitLabel, type Filters, type Market } from '../api'
import { Bars, Chart } from '../components/chart'
import { Empty, ErrorNotice, Loading, PageHeader, Section, Stat } from '../components/common'
import { Button } from '../components/ui/button'

export function MarketPage() {
  const [draft,setDraft]=useState<Filters>({})
  const [filters,setFilters]=useState<Filters>({})
  const catalog=useQuery({queryKey:['market',{}],queryFn:({signal})=>api.market({},signal)})
  const query=useQuery({queryKey:['market',filters],queryFn:({signal})=>api.market(filters,signal)})
  const options=catalog.data
  function dropdown(key:keyof Filters,title:string,values:string[]) {return <label>{title}<select value={draft[key]??''} onChange={e=>setDraft(previous=>({...previous,[key]:e.target.value,...(key==='brand'?{model:undefined}:{})}))}><option value="">All {title.toLowerCase()}</option>{values.map(value=><option value={value} key={value}>{label(value)}</option>)}</select></label>}
  return <div className="container page"><PageHeader subtitle="Market intelligence" title="Sri Lanka’s vehicle market, in data">
    Explore historical listings by brand, model, manufacture year and mileage.
  </PageHeader>
    <div className="surface"><form onSubmit={e=>{e.preventDefault();setFilters({...draft})}}>
      <h2><Filter size={19}/> Filter listings</h2>
      <div className="filter-grid">{dropdown('brand','Brands',(options?.by_brand??[]).map(row=>row.brand).sort())}
      {dropdown('model','Models',[...new Set((options?.by_model??[]).filter(row=>!draft.brand||row.brand===draft.brand).map(row=>row.model))].sort())}
      {dropdown('fuel_type','Fuels',(options?.by_fuel??[]).map(row=>row.fuel_type))}
      {dropdown('transmission','Transmissions',(options?.by_transmission??[]).map(row=>row.transmission))}
      <label>From year<input type="number" min={1886} max={Number(draft.year_max)||2025} value={draft.year_min??''} onChange={e=>setDraft({...draft,year_min:e.target.value})}/></label>
      <label>To year<input type="number" min={Number(draft.year_min)||1886} max={2025} value={draft.year_max??''} onChange={e=>setDraft({...draft,year_max:e.target.value})}/></label></div>
      <div className="actions"><Button type="submit">Apply filters</Button><Button type="button" variant="ghost" onClick={()=>{setDraft({});setFilters({})}}>Reset</Button></div>
    </form></div>
    {query.isPending?<Loading label="Loading historical market data…"/>:query.isError?<ErrorNotice error={query.error} retry={()=>void query.refetch()}/>:<MarketResults data={query.data}/>}
  </div>
}
function MarketResults({data}:{data:Market}) {
  const unit=unitLabel(data.price_unit)
  const brands=data.by_brand.slice(0,10),models=data.by_model.slice(0,10)
  const years=[...data.by_year].sort((a,b)=>a.manufacturing_year-b.manufacturing_year)
  return <div className="stack result-sections"><p className="notice" role="status"><Database size={17}/> Listings recorded {date(data.period[0])} to {date(data.period[1])}. Coverage varies by brand and the dataset contains seller asking prices.</p>
    {!data.total?<div className="surface"><Empty title="No matching listings">Adjust or reset your filters to see more results.</Empty></div>:<>
      <div className="stats-band"><Stat value={number(data.total,0)} label="Matching listings"/><Stat value={money(data.median!,data.price_unit)} label="Median asking price"/><Stat value={number(data.brands,0)} label="Brands"/><Stat value={number(data.models,0)} label="Brand–model pairs"/></div>
      <div className="two-columns">
        <Section title="Listing price distribution"><Chart title="Histogram of historical prices" data={[{type:'bar',x:data.histogram.map(bin=>(bin.upper+bin.lower)/2),y:data.histogram.map(bin=>bin.n),width:data.histogram.map(bin=>bin.upper-bin.lower),text:data.histogram.map(bin=>number(bin.lower)+'–'+number(bin.upper)),marker:{color:'#2563eb',line:{color:'#fff',width:1}},hovertemplate:'%{text}<br>%{y} listings<extra></extra>'}]} layout={{xaxis:{title:{text:unit}},yaxis:{title:{text:'Listings'}}}}/></Section>
        <Section title="Listings by brand"><Bars title="Listing counts by brand" labels={brands.map(row=>label(row.brand))} values={brands.map(row=>row.n)} horizontal axis="Listings"/></Section>
        <Section title="Median prices by brand"><Bars title="Median listing price by brand" labels={brands.map(row=>label(row.brand))} values={brands.map(row=>row.median)} counts={brands.map(row=>row.n)} horizontal axis={unit}/></Section>
        <Section title="Median prices by model"><Bars title="Median listing price by model" labels={models.map(row=>label(row.brand+' '+row.model))} values={models.map(row=>row.median)} counts={models.map(row=>row.n)} horizontal axis={unit}/></Section>
        <Section title="Manufacture year and price"><Trend title="Median price by manufacture year" x={years.map(row=>row.manufacturing_year)} values={years.map(row=>row.median)} counts={years.map(row=>row.n)} axis="Manufacture year" unit={unit}/></Section>
        <Section title="Mileage and price" description="Median prices by 50,000 km mileage band."><Trend title="Median price by mileage band" x={data.by_mileage.map(row=>row.mileage_band)} values={data.by_mileage.map(row=>row.median)} counts={data.by_mileage.map(row=>row.n)} axis="Band start (km)" unit={unit}/></Section>
        <Section title="Fuel type distribution"><Bars title="Listing counts by fuel type" labels={data.by_fuel.map(row=>label(row.fuel_type))} values={data.by_fuel.map(row=>row.n)} axis="Listings"/></Section>
        <Section title="Transmission distribution"><Bars title="Listing counts by transmission" labels={data.by_transmission.map(row=>label(row.transmission))} values={data.by_transmission.map(row=>row.n)} axis="Listings" color="#0d9488"/></Section>
      </div></>}</div>
}
function Trend({title,x,values,counts,axis,unit}:{title:string;x:number[];values:number[];counts:number[];axis:string;unit:string}) {
  return <Chart title={title} data={[{type:'scatter',mode:'lines+markers',x,y:values,customdata:counts,line:{color:'#0d9488',width:2},hovertemplate:'%{x}<br>Median %{y:,.2f}<br>%{customdata} listings<extra></extra>'}]} layout={{xaxis:{title:{text:axis}},yaxis:{title:{text:unit},gridcolor:'#e2e8f0'}}}/>
}
export function Methodology() {
  const performance=useQuery({queryKey:['performance'],queryFn:({signal})=>api.performance(signal)})
  const info=useQuery({queryKey:['model-info'],queryFn:({signal})=>api.information(signal)})
  const shap=useQuery({queryKey:['global-shap'],queryFn:({signal})=>api.globalShap(signal)})
  const p=performance.data, m=info.data,g=shap.data
  const interval=p?.intervals
  return <div className="container page"><PageHeader subtitle="Machine learning methodology" title="See how the model works">
    Explore the dataset, evaluation results, price intervals and feature contributions behind the estimates.
  </PageHeader><div className="stack">
    {[performance,info,shap].map((query,i)=>query.isError?<ErrorNotice key={i} error={query.error} retry={()=>void query.refetch()}/>:query.isPending?<Loading key={i}/>:null)}
    {m && <div className="two-columns"><Section title="Sri Lankan listing dataset">
      <div className="mini-stats"><Stat label="Original listings" value={number(m.dataset.original_records,0)}/><Stat label="Cleaned listings" value={number(m.dataset.cleaned_records,0)}/></div><p>Observed {date(m.dataset.period[0])} to {date(m.dataset.period[1])}.</p>
      <a className="text-link" href={m.dataset.source} target="_blank" rel="noreferrer">Dataset source on Kaggle</a>{m.dataset_publication_url && <p><a className="text-link" href={m.dataset_publication_url}>Published cleaned dataset</a></p>}
    </Section><Section title="Model workflow"><ul className="workflow"><li><Database size={19}/> Clean listings and remove exact duplicates</li><li><TrendingUp size={19}/> Fit and tune models using forward validation</li><li><Layers3 size={19}/> Evaluate later listings and compute SHAP</li></ul><p>{m.methodology}</p></Section></div>}
    {p && <><Section title="Model comparison" description={'Selected model: '+modelName(p.selected)+'. Selection used the lowest forward-validation MAE before evaluating the holdout.'}>
      <p className="muted">{number(p.training_rows,0)} training listings · {number(p.test_rows,0)} holdout listings · {p.fold_sizes.length} validation folds · MAE and RMSE in {unitLabel(p.dataset.unit)}</p>
      <div className="table-wrap"><table><thead><tr>{['Model','Default CV MAE','Tuned CV MAE','Holdout MAE','RMSE','R²','MAPE'].map(name=><th key={name}>{name}</th>)}</tr></thead><tbody>
        {Object.entries(p.models).map(([name,row])=><tr key={name} className={name===p.selected?'different':undefined}><th>{modelName(name)}{name===p.selected?' · Selected':''}</th><td>{number(row.default_validation_mae,3)}</td><td>{row.tuned_validation_mae===null?'—':number(row.tuned_validation_mae,3)}</td><td>{number(row.test.mae,3)}</td><td>{number(row.test.rmse,3)}</td><td>{number(row.test.r2,3)}</td><td>{number(row.test.mape_percent)}%</td></tr>)}
      </tbody></table></div>
    </Section><div className="two-columns"><Section title="Actual versus predicted prices" description={'Later holdout listings · '+unitLabel(p.dataset.unit)}>
      <Chart title="Actual versus predicted prices scatter plot" data={[{type:'scatter',mode:'markers',x:p.actual_vs_predicted.map(row=>row.actual),y:p.actual_vs_predicted.map(row=>row.predicted),marker:{color:'#2563eb',opacity:.64},hovertemplate:'Actual %{x:,.2f}<br>Predicted %{y:,.2f}<extra></extra>'}]} layout={{xaxis:{title:{text:'Actual'}},yaxis:{title:{text:'Predicted'}}}}/>
    </Section>{interval && <Section title="Prediction interval evaluation" description="Separate CatBoost quantile models estimate the lower and upper bounds.">
      <div className="mini-stats"><Stat label="Nominal coverage" value={number(interval.nominal_coverage*100)+'%'}/><Stat label="Observed coverage" value={number(interval.empirical_coverage*100,3)+'%'}/><Stat label="Mean interval width" value={money(interval.width,p.dataset.unit)}/><Stat label="Crossings before ordering" value={interval.crossings}/></div><p className="muted">Lower pinball loss {number(interval.lower_loss,3)} · Upper pinball loss {number(interval.upper_loss,3)}</p>
    </Section>}</div>
    <Section title="Optuna tuning" description="Completed trials use validation MAE as their objective.">
      <div className="two-columns">{Object.entries(p.models).filter(([,row])=>row.trials.length>0).map(([name,row])=><details key={name} open={name===p.selected}><summary>{modelName(name)} · {row.trials.length} trials</summary>
        <ul className="parameter-list">{Object.entries(row.params).map(([key,value])=><li key={key}><span>{label(key)}</span><strong>{typeof value==='number'?number(value,6):value}</strong></li>)}</ul>
      </details>)}</div>
    </Section></>}
    {g && <Section title="Global SHAP feature importance" description={number(g.sample_size,0)+' training listings · Mean absolute contributions in '+unitLabel(g.output_scale)}>
      <Bars title="Mean absolute SHAP contribution by feature" horizontal labels={g.mean_absolute_shap.map(row=>label(row.feature))} values={g.mean_absolute_shap.map(row=>row.mean_absolute_shap)} color="#0d9488" axis={unitLabel(g.output_scale)}/>
      <p className="muted">These contributions describe model associations. Maximum measured additivity error {number(g.maximum_additivity_error,7)}.</p>
    </Section>}
    {m && <Section title="Model limitations"><ul className="limitations">{m.limitations.map(item=><li key={item}>{item}</li>)}</ul>{m.dataset.unit!=='LKR' && <p>Price values are in source units because the LKR conversion is unverified.</p>}</Section>}
  </div></div>
}
