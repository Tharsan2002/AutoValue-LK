import { useQuery } from '@tanstack/react-query'
import { ChartNoAxesCombined, GitCompareArrows, Gauge, Layers3, MapPin, ScanLine, SlidersHorizontal } from 'lucide-react'
import { Link } from 'react-router-dom'
import { api, date, modelName, number } from '../api'
import { ErrorNotice, Loading, Stat } from '../components/common'
import { Button } from '../components/ui/button'

const features = [
  {icon:Gauge,title:'Vehicle valuation',text:'Estimate a listing price and see the model’s predicted range for your vehicle.',path:'/valuation'},
  {icon:GitCompareArrows,title:'Vehicle comparison',text:'Compare specifications, estimated prices and what drives the difference.',path:'/compare'},
  {icon:ChartNoAxesCombined,title:'Market insights',text:'Explore historical asking prices by brand, model, year and mileage.',path:'/market'},
  {icon:Layers3,title:'Explainable AI',text:'See which features move the estimate and how the model was evaluated.',path:'/methodology'},
]
export function Home() {
  const overview = useQuery({queryKey:['overview'],queryFn:({signal})=>api.overview(signal)})
  const health = useQuery({queryKey:['health'],queryFn:({signal})=>api.health(signal)})
  const stats = overview.data
  return <div className="home">
    <section className="container hero"><div className="hero-copy">
      <p className="eyebrow hero-eyebrow"><MapPin size={15}/> Built for Sri Lanka</p>
      <h1>Know the Value.<br/><span>Make Better Decisions.</span></h1>
      <p className="hero-description">Understand what a vehicle could list for, see which details influence the estimate, and explore historical asking prices across Sri Lanka.</p>
      <div className="actions"><Button asChild><Link to="/valuation">Value Your Vehicle</Link></Button><Button variant="outline" asChild><Link to="/market">Explore the market</Link></Button></div>
      <div className="hero-note"><span className={health.data?.model_ready?'status-dot':'status-dot offline'}/>{health.data?.model_ready?'Valuation model online':health.isPending?'Checking model availability…':'Valuation API unavailable'}</div>
    </div><div className="hero-photo"><img src="/vehicle-hero.jpg" alt="Automotive photograph of a sports sedan"/><span><ScanLine size={17}/> Vehicle market intelligence</span></div></section>
    <section className="container home-stats" aria-label="Platform statistics">
      {overview.isPending ? <Loading label="Loading platform statistics…"/> : overview.isError ? <ErrorNotice error={overview.error} retry={()=>void overview.refetch()}/> : stats && <div className="stats-band"><Stat value={number(stats.total,0)} label="Historical listings"/><Stat value={number(stats.brands,0)} label="Vehicle brands"/><Stat value={number(stats.models,0)} label="Brand–model pairs"/><Stat value={modelName(stats.selected_model)} label="Selected model"/></div>}
    </section>
    <section className="container home-features"><p className="eyebrow">Explore AutoValue LK</p><h2>Make sense of the asking price.</h2>
      <div className="feature-grid">{features.map(({icon:Icon,title,text,path})=><Link key={path} to={path} className="feature-card"><span className="feature-icon"><Icon size={23}/></span><h3>{title}</h3><p>{text}</p><span className="feature-link">Explore {title.toLowerCase()}</span></Link>)}</div>
    </section>
    <section className="home-process"><div className="container process-inner"><div><p className="eyebrow">From specification to estimate</p><h2>How it works</h2>{stats && <p className="muted">Listings recorded {date(stats.dataset.period[0])} to {date(stats.dataset.period[1])}.</p>}</div><div className="process-steps">
      <div><SlidersHorizontal size={21}/><h3>Enter specifications</h3><p>Choose the vehicle and enter its year, mileage and engine size.</p></div>
      <div><Gauge size={21}/><h3>Get an estimate</h3><p>View the predicted asking price and the estimated price interval.</p></div>
      <div><Layers3 size={21}/><h3>See what matters</h3><p>Use feature contributions to understand why the estimate moves.</p></div>
    </div></div></section>
  </div>
}
