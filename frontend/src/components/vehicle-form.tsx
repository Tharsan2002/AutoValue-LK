import { useId } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api, label, number, type NumericField, type Vehicle } from '../api'
import { ErrorNotice, Loading } from './common'

export type Draft = Record<keyof Vehicle,string>
export const blankVehicle:Draft = {brand:'',model:'',fuel_type:'',transmission:'',manufacturing_year:'',mileage:'',engine_capacity:''}
export const numericFields:NumericField[] = ['manufacturing_year','mileage','engine_capacity']
export const names:Record<keyof Vehicle,string> = {brand:'Brand',model:'Model',fuel_type:'Fuel type',transmission:'Transmission',manufacturing_year:'Manufacture year',mileage:'Mileage (km)',engine_capacity:'Engine capacity (cc)'}
export function toVehicle(draft:Draft):Vehicle {
  return {...draft,manufacturing_year:Number(draft.manufacturing_year),mileage:Number(draft.mileage),engine_capacity:Number(draft.engine_capacity)}
}
export function useVehicleOptions(brand:string,model:string) {
  return useQuery({queryKey:['options',brand,model],queryFn:({signal})=>api.options(brand,model,signal),enabled:!!brand&&!!model})
}
export function VehicleFields({draft,onChange,title}:{draft:Draft;onChange:(value:Draft)=>void;title:string}) {
  const id = useId()
  const brands = useQuery({queryKey:['brands'],queryFn:({signal})=>api.brands(signal)})
  const metadata = useQuery({queryKey:['metadata'],queryFn:({signal})=>api.metadata(signal)})
  const models = useQuery({queryKey:['models',draft.brand],queryFn:({signal})=>api.models(draft.brand,signal),enabled:!!draft.brand})
  const options = useVehicleOptions(draft.brand,draft.model)
  const pairs = options.data?.combinations ?? []
  const fuels = [...new Set(pairs.map(({fuel_type})=>fuel_type))]
  const transmissions = pairs.filter(pair=>pair.fuel_type===draft.fuel_type).map(pair=>pair.transmission)
  const queries = [brands,metadata,models,options]
  function update(field:keyof Vehicle,value:string) {
    const next = {...draft,[field]:value}
    if (field==='brand') next.model=''
    if (field==='brand'||field==='model') { next.fuel_type=''; next.transmission='' }
    if (field==='fuel_type') next.transmission=''
    onChange(next)
  }
  function dropdown(field:keyof Vehicle,values:string[],disabled:boolean,placeholder:string) {
    return <label htmlFor={id+field}>{names[field]}<select required id={id+field} value={draft[field]} disabled={disabled}
      onChange={event=>update(field,event.target.value)}><option value="">{placeholder}</option>
      {values.map(value=><option key={value} value={value}>{label(value)}</option>)}</select></label>
  }
  if (brands.isPending || metadata.isPending) return <Loading label="Loading vehicle specifications…"/>
  return <fieldset className="vehicle-fields"><legend>{title}</legend>
    {queries.map((query,index)=>query.isError && <ErrorNotice key={index} error={query.error} retry={()=>void query.refetch()}/>)}
    <div className="fields">
      {dropdown('brand',brands.data?.brands??[],!brands.data,'Choose brand')}
      {dropdown('model',models.data?.models??[],!models.data,models.isFetching?'Loading models…':'Choose model')}
      {dropdown('fuel_type',fuels,!options.data,options.isFetching?'Loading options…':'Choose fuel')}
      {dropdown('transmission',transmissions,!draft.fuel_type,'Choose transmission')}
      {numericFields.map(field=>{
        const range=metadata.data?.ranges[field]
        const typical=options.data?.ranges[field]
        return <label key={field} htmlFor={id+field}>{names[field]}
          <input required type="number" id={id+field} min={range?.min} max={range?.max}
            step={field==='manufacturing_year'?1:'any'} value={draft[field]} onChange={event=>update(field,event.target.value)}
            aria-describedby={typical?id+field+'-range':undefined} placeholder={range ? number(range.min,0)+'–'+number(range.max,0) : undefined}/>
          {typical && <small id={id+field+'-range'}>Observed for this model {number(typical.min)}–{number(typical.max)}</small>}
        </label>
      })}
    </div>
    {options.data && <p className="muted field-note">{number(options.data.comparable_listings,0)} training listings for this brand and model</p>}
  </fieldset>
}
export const complete = (draft:Draft) => Object.values(draft).every(value=>value.trim()!=='')

