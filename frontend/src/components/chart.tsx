import { useEffect, useRef, useState } from 'react'
import type { Data, Layout } from 'plotly.js'

export function Chart({ data, layout, title }: {data:Data[];layout?:Partial<Layout>;title:string}) {
  const node = useRef<HTMLDivElement>(null)
  const [failed,setFailed] = useState(false)
  useEffect(() => {
    const element = node.current!
    let active = true
    let cleanup:(()=>void)|undefined
    import('plotly.js-basic-dist-min').then(async Plotly => {
      if (!active) return
      cleanup = () => Plotly.purge(element)
      await Plotly.react(element,data,{
        autosize:true,height:305,paper_bgcolor:'transparent',plot_bgcolor:'transparent',
        font:{family:'Inter Variable, sans-serif',color:'#334155',size:12},
        margin:{t:18,b:50,l:70,r:18},hoverlabel:{bgcolor:'#0f172a',font:{color:'#fff'}},...layout,
      },{responsive:true,displaylogo:false,displayModeBar:false,scrollZoom:false})
    }).catch(() => { if (active) setFailed(true) })
    return () => { active=false; cleanup?.() }
  },[data,layout])
  return <><div ref={node} className="chart" aria-label={title} role="img"/>{failed && <p role="alert">The interactive chart could not load. Refresh the page to retry.</p>}</>
}
export function Bars({title,labels,values,horizontal=false,color='#2563eb',axis,counts}:{
  title:string;labels:(string|number)[];values:number[];horizontal?:boolean;color?:string|string[];axis?:string;counts?:number[]
}) {
  const data:Data = {type:'bar',orientation:horizontal?'h':'v',x:horizontal?values:labels,y:horizontal?labels:values,
    marker:{color},customdata:counts,hovertemplate:horizontal
      ? '%{y}<br>%{x:,.2f}'+(counts?'<br>%{customdata} listings':'')+'<extra></extra>'
      : '%{x}<br>%{y:,.2f}'+(counts?'<br>%{customdata} listings':'')+'<extra></extra>'}
  return <Chart title={title} data={[data]} layout={horizontal
    ? {margin:{t:14,b:50,l:145,r:16},xaxis:{title:{text:axis??''},gridcolor:'#e2e8f0',zerolinecolor:'#94a3b8'},yaxis:{autorange:'reversed',automargin:true}}
    : {xaxis:{automargin:true},yaxis:{title:{text:axis??''},gridcolor:'#e2e8f0'}}}/>
}
