import { useMutation } from '@tanstack/react-query'
import { CircleAlert, Layers3 } from 'lucide-react'
import { api, label, money, number, unitLabel, type Explanation, type Prediction } from '../api'
import { Bars } from './chart'
import { ErrorNotice, Section, Stat } from './common'
import { Button } from './ui/button'

export function PredictionSummary({result,title='Estimated listing price'}:{result:Prediction;title?:string}) {
  const bounds = result.prediction_interval
  const history = result.data_support.historical_asking_prices
  return <section className="surface prediction-summary" aria-live="polite"><div className="result-top"><div>
    <p className="eyebrow">{title}</p><h2>{money(result.predicted_price,result.price_unit)}</h2>
    <p>{label(result.vehicle.brand)} {label(result.vehicle.model)} · {result.vehicle.manufacturing_year}</p></div>
    <span className="feature-icon"><Layers3 size={24}/></span></div>
    <div className="interval"><strong>Estimated price interval</strong>
      <span>{money(bounds.lower,result.price_unit)} to {money(bounds.upper,result.price_unit)}</span>
      <small>{number(bounds.nominal_coverage*100)}% nominal · {number(bounds.empirical_coverage*100,3)}% observed holdout coverage</small>
    </div>
    {history && <div className="interval"><strong>Comparable historical listings</strong>
      <span>Median asking price {money(history.median,result.price_unit)}</span>
      <small>{number(history.n,0)} training listings ? Middle 50% {money(history.lower_quartile,result.price_unit)} to {money(history.upper_quartile,result.price_unit)}</small>
    </div>}
    {result.warnings.length>0 && <ul className="warning-list">{result.warnings.map(warning=><li key={warning}><CircleAlert size={16}/><span>{warning}</span></li>)}</ul>}
  </section>
}
export function ExplanationPanel({result,title='What influenced the estimate?'}:{result:Prediction;title?:string}) {
  const retry = useMutation({mutationFn:()=>api.explain(result.vehicle)})
  const explanation = retry.data?.explanation ?? result.explanation
  return <Section title={title} description="SHAP contributions measure how the fitted model moved from its baseline. They describe associations.">
    {explanation ? <ExplanationDetail explanation={explanation}/> : <div className="stack">
      <p className="muted">An explanation was unavailable for this estimate.</p>
      {retry.isError && <ErrorNotice error={retry.error}/>}
      <Button variant="outline" onClick={()=>retry.mutate()} disabled={retry.isPending}>{retry.isPending?'Calculating…':'Retry explanation'}</Button>
    </div>}
  </Section>
}
function ExplanationDetail({explanation}:{explanation:Explanation}) {
  const scale=explanation.output_scale
  return <><div className="mini-stats"><Stat label="Model baseline" value={money(explanation.baseline_value,scale)}/>
    <Stat label="Final estimate" value={money(explanation.predicted_value,scale)}/></div>
    <Bars title="Individual SHAP contributions" horizontal labels={explanation.contributions.map(effect=>effect.display_name)}
      values={explanation.contributions.map(effect=>effect.contribution)} color={explanation.contributions.map(effect=>effect.direction==='higher'?'#0d9488':effect.direction==='lower'?'#2563eb':'#94a3b8')}
      axis={unitLabel(scale)}/>
    <ul className="effects">{explanation.contributions.slice(0,3).map(effect=><li key={effect.feature}><strong>{effect.display_name}</strong> ({String(effect.value)}) {effect.direction==='neutral'?'had no effect on the estimate':<>moved the estimate {effect.direction} by <strong>{money(effect.absolute_contribution,scale)}</strong></>}.</li>)}</ul>
    {!explanation.additive && <p role="alert" className="notice">The contributions did not fully reconcile with the prediction.</p>}</>
}

