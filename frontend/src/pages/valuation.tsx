import { useState, type FormEvent } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Calculator, Plus, SlidersHorizontal, X } from 'lucide-react'
import { api, label, money, number, unitLabel, type Scenario, type Prediction, type NumericField } from '../api'
import { Empty, ErrorNotice, Loading, PageHeader, Section, Stat } from '../components/common'
import { ExplanationPanel, PredictionSummary } from '../components/prediction'
import { blankVehicle, complete, names, numericFields, toVehicle, useVehicleOptions, VehicleFields } from '../components/vehicle-form'
import { Button } from '../components/ui/button'

export function Valuation() {
  const [draft,setDraft] = useState(blankVehicle)
  const query = useMutation({mutationFn:api.predict})
  function submit(event:FormEvent) { event.preventDefault(); if(complete(draft)) query.mutate(toVehicle(draft)) }
  return <div className="container page"><PageHeader subtitle="Vehicle valuation" title="What could your vehicle list for?">
    Enter the specifications to get a historical asking-price estimate and see what influences it.
  </PageHeader>
    <div className="work-grid"><form className="surface" onSubmit={submit}>
      <VehicleFields title="Vehicle specifications" draft={draft} onChange={value=>{setDraft(value);query.reset()}}/>
      <Button className="form-submit" type="submit" disabled={!complete(draft)||query.isPending}><Calculator size={18}/>{query.isPending?'Estimating…':'Get valuation'}</Button>
    </form><div className="stack">
      {query.isPending?<Loading label="Calculating your valuation…"/>:query.isError?<ErrorNotice error={query.error} retry={()=>query.mutate(toVehicle(draft))}/>:query.data?<PredictionSummary result={query.data}/>:<div className="surface"><Empty title="Your valuation will appear here">Complete the vehicle specifications to see the estimate and price interval.</Empty></div>}
    </div></div>
    {query.data && <div className="stack result-sections"><ExplanationPanel result={query.data}/><div className="tool-grid"><AskingPanel result={query.data}/><WhatIfPanel result={query.data}/></div></div>}
  </div>
}
function AskingPanel({result}:{result:Prediction}) {
  const [asking,setAsking] = useState('')
  const action = useMutation({mutationFn:()=>api.analyze(result.vehicle,Number(asking))})
  const status = action.data?.classification
  return <Section title="Check an asking price" description="Compare a seller’s price with this vehicle’s modeled listing price.">
    <form className="stack" onSubmit={event=>{event.preventDefault();action.mutate()}}>
      <label>Asking price ({unitLabel(result.price_unit)})<input required type="number" step="any" min="0" value={asking} onChange={e=>{setAsking(e.target.value);action.reset()}}/></label>
      <Button type="submit" variant="outline" disabled={action.isPending||!asking||Number(asking)<=0}>{action.isPending?'Comparing…':'Analyze asking price'}</Button>
    </form>
    {action.isError && <ErrorNotice error={action.error} retry={()=>action.mutate()}/>}
    {action.data && <div className="tool-result" aria-live="polite">
      <strong>{status?label(status)+' estimated range':'Range classification unavailable'}</strong>
      {!status && <p className="muted">Observed coverage fell below the model’s threshold for classifying asking prices.</p>}
      <p>{money(action.data.absolute_difference,result.price_unit)} absolute difference · {number(action.data.percentage_difference)}% relative to the estimate</p>
    </div>}
  </Section>
}
type ScenarioDraft = { field:keyof Scenario; value:string }
const scenarioNames = [...numericFields,'fuel_type','transmission'] as (keyof Scenario)[]
function WhatIfPanel({result}:{result:Prediction}) {
  const [scenarios,setScenarios] = useState<ScenarioDraft[]>([{field:'mileage',value:''}])
  const options = useVehicleOptions(result.vehicle.brand,result.vehicle.model)
  const action = useMutation({mutationFn:()=>api.whatIf(result.vehicle,scenarios.map(({field,value})=>({[field]:numericFields.includes(field as NumericField)?Number(value):value})))})
  const combos = options.data?.combinations??[]
  function edit(index:number,change:Partial<ScenarioDraft>) { setScenarios(values=>values.map((item,i)=>i===index?{...item,...change}:item));action.reset() }
  return <Section title="What-if analysis" description="Change one specification at a time to see how this model’s estimate responds.">
    <form className="stack" onSubmit={event=>{event.preventDefault();action.mutate()}}>
      {scenarios.map(({field,value},index)=>{
        const categorical=field==='fuel_type'||field==='transmission'
        const choices=field==='fuel_type'?combos.filter(pair=>pair.transmission===result.vehicle.transmission).map(pair=>pair.fuel_type):combos.filter(pair=>pair.fuel_type===result.vehicle.fuel_type).map(pair=>pair.transmission)
        return <div className="scenario" key={index}><label>Specification<select value={field} onChange={event=>edit(index,{field:event.target.value as keyof Scenario,value:''})}>{scenarioNames.map(name=><option key={name} value={name}>{names[name]}</option>)}</select></label>
          <label>New value{categorical?<select required value={value} onChange={event=>edit(index,{value:event.target.value})}><option value="">Choose value</option>{[...new Set(choices)].map(choice=><option key={choice} value={choice}>{label(choice)}</option>)}</select>:<input required type="number" min="0" step={field==='manufacturing_year'?1:'any'} value={value} placeholder={String(result.vehicle[field])} onChange={event=>edit(index,{value:event.target.value})}/>}</label>
          {scenarios.length>1 && <Button type="button" variant="ghost" aria-label={'Remove scenario '+(index+1)} onClick={()=>{setScenarios(items=>items.filter((_,i)=>i!==index));action.reset()}}><X size={18}/></Button>}</div>
      })}
      <div className="actions"><Button type="submit" disabled={scenarios.some(item=>!item.value)||action.isPending}><SlidersHorizontal size={16}/>{action.isPending?'Running…':'Run scenarios'}</Button>
        <Button type="button" variant="outline" disabled={scenarios.length>=5} onClick={()=>{setScenarios(items=>[...items,{field:'mileage',value:''}]);action.reset()}}><Plus size={16}/> Add scenario</Button></div>
    </form>
    {action.isError && <ErrorNotice error={action.error} retry={()=>action.mutate()}/>}
    {action.data && <div className="stack tool-result"><p className="muted">{action.data.interpretation}</p>{action.data.scenarios.map(({prediction,signed_change,percentage_change},index)=><details key={index} open={index===0}><summary>{names[scenarios[index].field]} · {money(prediction.predicted_price,prediction.price_unit)}</summary>
      <p>{signed_change>0?'+':''}{money(signed_change,prediction.price_unit)} ({number(percentage_change)}%)</p><PredictionSummary result={prediction} title="Scenario estimate"/><ExplanationPanel result={prediction} title="Scenario contributions"/></details>)}</div>}
  </Section>
}
export function Compare() {
  const [first,setFirst]=useState(blankVehicle)
  const [second,setSecond]=useState(blankVehicle)
  const action=useMutation({mutationFn:()=>api.compare(toVehicle(first),toVehicle(second))})
  const compared=action.data
  return <div className="container page"><PageHeader subtitle="Vehicle comparison" title="Compare vehicles side by side">
    See how specifications, modeled prices and feature contributions differ between two vehicles.
  </PageHeader><form onSubmit={event=>{event.preventDefault();if(complete(first)&&complete(second))action.mutate()}}>
    <div className="two-columns"><div className="surface"><VehicleFields title="Vehicle A" draft={first} onChange={draft=>{setFirst(draft);action.reset()}}/></div>
      <div className="surface"><VehicleFields title="Vehicle B" draft={second} onChange={draft=>{setSecond(draft);action.reset()}}/></div></div>
    <Button className="form-submit" type="submit" disabled={!complete(first)||!complete(second)||action.isPending}>{action.isPending?'Comparing…':'Compare vehicles'}</Button>
  </form>
  {action.isPending && <Loading label="Valuing both vehicles…"/>}
  {action.isError && <ErrorNotice error={action.error} retry={()=>action.mutate()}/>}
  {compared && <div className="stack result-sections">
    <div className="mini-stats"><Stat label="Absolute price difference" value={money(compared.absolute_difference,compared.first.price_unit)}/><Stat label="Vehicle B relative to A" value={number(compared.percentage_change_from_first)+'%'}/></div>
    <div className="two-columns"><PredictionSummary result={compared.first} title="Vehicle A estimate"/><PredictionSummary result={compared.second} title="Vehicle B estimate"/></div>
    <Section title="Specification comparison"><div className="table-wrap"><table><thead><tr><th>Specification</th><th>Vehicle A</th><th>Vehicle B</th></tr></thead><tbody>
      {Object.entries(names).map(([field,name])=>{const key=field as keyof typeof names;return <tr key={key} className={compared.specification_differences[key]?'different':undefined}><th>{name}</th><td>{String(compared.first.vehicle[key])}</td><td>{String(compared.second.vehicle[key])}</td></tr>})}
    </tbody></table></div></Section><div className="two-columns"><ExplanationPanel result={compared.first} title="Vehicle A contributions"/><ExplanationPanel result={compared.second} title="Vehicle B contributions"/></div>
  </div>}</div>
}
