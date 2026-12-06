import { resolveApiOrigin } from './api-origin'

export type Vehicle = { brand:string; model:string; manufacturing_year:number; mileage:number; engine_capacity:number; fuel_type:string; transmission:string }
export type NumericField = 'manufacturing_year' | 'mileage' | 'engine_capacity'
export type Range = { min:number; max:number }
export type Options = { ranges:Record<NumericField,Range>; comparable_listings:number; combinations:Pick<Vehicle,'fuel_type'|'transmission'>[] }
export type Metadata = { features:string[]; ranges:Record<NumericField,Range>; categorical_options:Record<string,string[]>; price_unit:string }
export type Dataset = { source:string; original_records:number; cleaned_records:number; removed_duplicates:number; period:string[]; unit:string; feature_count:number }
export type Overview = { dataset:Dataset; selected_model:string; total:number; brands:number; models:number }
export type Effect = { feature:string; display_name:string; value:string|number; contribution:number; direction:'higher'|'lower'|'neutral'; absolute_contribution:number }
export type Explanation = { baseline_value:number; predicted_value:number; output_scale:string; additive:boolean; contributions:Effect[] }
export type Interval = { lower:number; upper:number; nominal_coverage:number; empirical_coverage:number; usable_for_classification:boolean }
export type Prediction = { predicted_price:number; currency:string|null; price_unit:string; vehicle:Vehicle; prediction_interval:Interval; explanation:Explanation|null; model_information:{selected:string}; data_support:{comparable_listings:number; historical_asking_prices?:{n:number; median:number; lower_quartile:number; upper_quartile:number}}; warnings:string[] }
export type AskingResult = { prediction:Prediction; asking_price:number; absolute_difference:number; percentage_difference:number; classification:'below'|'within'|'above'|null }
export type Comparison = { first:Prediction; second:Prediction; absolute_difference:number; percentage_change_from_first:number; specification_differences:Partial<Record<keyof Vehicle,[string|number,string|number]>> }
export type Scenario = Partial<Omit<Vehicle,'brand'|'model'>>
export type WhatIf = { original:Prediction; scenarios:{prediction:Prediction; absolute_change:number; signed_change:number; percentage_change:number}[]; interpretation:string }
type Group<T extends string,V=string> = { n:number; median:number } & Record<T,V>
export type Market = { total:number; brands:number; models:number; median:number|null; minimum:number|null; maximum:number|null; period:string[]; price_unit:string; by_brand:Group<'brand'>[]; by_model:Group<'brand'|'model'>[]; by_year:Group<'manufacturing_year',number>[]; by_mileage:Group<'mileage_band',number>[]; by_fuel:Group<'fuel_type'>[]; by_transmission:Group<'transmission'>[]; histogram:{lower:number;upper:number;n:number}[] }
export type Filters = { brand?:string; model?:string; fuel_type?:string; transmission?:string; year_min?:string; year_max?:string }
type Trial = { number:number; value:number|null; state:string; parameters:Record<string,string|number> }
type Model = { selection_mae:number; default_validation_mae:number; tuned_validation_mae:number|null; fit_seconds:number; params:Record<string,string|number>; trials:Trial[]; test:{mae:number;rmse:number;r2:number;mape_percent:number} }
export type Performance = { dataset:Dataset; selected:string; models:Record<string,Model>; training_rows:number; test_rows:number; cutoff:string; purged_test_rows:number; fold_sizes:number[][]; intervals:{nominal_coverage:number; empirical_coverage:number; width:number; crossings:number; lower_loss:number;upper_loss:number}; actual_vs_predicted:{actual:number;predicted:number}[] }
export type ModelInfo = { dataset:Dataset; selected:string; fitted_parameters:Record<string,string|number>; features:string[]; methodology:string; limitations:string[]; dataset_publication_url:string|null }
export type GlobalShap = { mean_absolute_shap:{feature:string; mean_absolute_shap:number}[]; maximum_additivity_error:number; methodology:string; sample_size:number; output_scale:string }
export const apiBase = resolveApiOrigin(import.meta.env.VITE_API_BASE_URL, import.meta.env.DEV)
async function request<T>(path:string, body?:object, query?:Record<string,string|undefined>, signal?:AbortSignal):Promise<T> {
  const url = new URL(apiBase + '/api/v1' + path)
  Object.entries(query ?? {}).forEach(([key,value]) => { if(value) url.searchParams.set(key,value) })
  let response:Response
  try {
    response = await fetch(url, { signal, ...(body ? { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) } : {}) })
  } catch (error) {
    if (signal?.aborted) throw error
    throw new Error('Could not reach the valuation API. Check that the backend is running and allows this site.')
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    const detail = data.detail
    const message = typeof detail === 'string' ? detail : Array.isArray(detail)
      ? detail.map((item:{loc?:string[];msg:string}) => [item.loc?.slice(1).join(' '),item.msg].filter(Boolean).join(' — ')).join('. ')
      : response.status === 503 ? 'The model is temporarily unavailable.' : 'The request failed. Please try again.'
    throw new Error(message)
  }
  return response.json() as Promise<T>
}
export const api = {
  health: (signal?:AbortSignal) => request<{model_ready:boolean}>('/health',undefined,undefined,signal),
  overview: (signal?:AbortSignal) => request<Overview>('/overview',undefined,undefined,signal),
  metadata: (signal?:AbortSignal) => request<Metadata>('/metadata',undefined,undefined,signal),
  brands: (signal?:AbortSignal) => request<{brands:string[]}>('/vehicles/brands',undefined,undefined,signal),
  models: (brand:string,signal?:AbortSignal) => request<{models:string[]}>('/vehicles/models',undefined,{brand},signal),
  options: (brand:string,model:string,signal?:AbortSignal) => request<Options>('/vehicles/options',undefined,{brand,model},signal),
  predict: (vehicle:Vehicle) => request<Prediction>('/predict',{...vehicle,include_explanation:true}),
  explain: (vehicle:Vehicle) => request<Prediction>('/explain',vehicle),
  analyze: (vehicle:Vehicle,asking_price:number) => request<AskingResult>('/analyze-price',{...vehicle,asking_price,include_explanation:false}),
  compare: (first:Vehicle,second:Vehicle) => request<Comparison>('/compare',{first,second,include_explanation:true}),
  whatIf: (vehicle:Vehicle,scenarios:Scenario[]) => request<WhatIf>('/what-if',{vehicle,scenarios,include_explanation:true}),
  market: (filters:Filters,signal?:AbortSignal) => request<Market>('/market-insights',undefined,filters,signal),
  performance: (signal?:AbortSignal) => request<Performance>('/model-performance',undefined,undefined,signal),
  information: (signal?:AbortSignal) => request<ModelInfo>('/model-information',undefined,undefined,signal),
  globalShap: (signal?:AbortSignal) => request<GlobalShap>('/explainability/global',undefined,undefined,signal),
}
export const number = (value:number, digits=2) => new Intl.NumberFormat('en-LK',{maximumFractionDigits:digits}).format(value)
export const label = (value:string) => value.replaceAll('_',' ').replace(/\b\w/g, letter => letter.toUpperCase())
export const modelName = (value:string) => ({linear:'Linear regression',random_forest:'Random Forest',xgboost:'XGBoost',catboost:'CatBoost'}[value] ?? label(value))
export const unitLabel = (unit:string) => unit === 'LKR' ? 'LKR' : 'source units'
export const money = (value:number, unit:string) => unit === 'LKR'
  ? new Intl.NumberFormat('en-LK',{style:'currency',currency:'LKR',maximumFractionDigits:2}).format(value)
  : number(value) + ' source units'
export const date = (value:string) => new Intl.DateTimeFormat('en-LK',{day:'numeric',month:'short',year:'numeric',timeZone:'UTC'}).format(new Date(value))

