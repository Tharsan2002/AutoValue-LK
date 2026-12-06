import { StrictMode,useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { CarFront, CircleHelp } from 'lucide-react'
import '@fontsource-variable/inter'
import './styles.css'
import { apiBase } from './api'
import { Home } from './pages/home'
import { Valuation, Compare } from './pages/valuation'
import { MarketPage, Methodology } from './pages/insights'

const links = [['/','Home'],['/valuation','Valuation'],['/compare','Compare'],['/market','Market Insights'],['/methodology','Methodology']]
function Brand(){return <Link to="/" className="brand" aria-label="AutoValue LK home"><span className="brand-icon"><CarFront size={22}/></span><span>AutoValue<span className="blue"> LK</span></span></Link>}
function App() {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0,0); document.title = (links.find(([path]) => path === pathname)?.[1] ?? 'Page unavailable') + ' | AutoValue LK' },[pathname])
  return <><a className="skip" href="#main">Skip to content</a><header className="site-header"><div className="container navigation">
    <Brand/><nav aria-label="Main navigation">{links.map(([path,name])=><NavLink key={path} to={path} end>{name}</NavLink>)}</nav>
    <Link className="button button-primary header-cta" to="/valuation">Value a vehicle</Link></div></header>
    <main id="main"><Routes><Route path="/" element={<Home/>}/><Route path="/valuation" element={<Valuation/>}/><Route path="/compare" element={<Compare/>}/><Route path="/market" element={<MarketPage/>}/><Route path="/methodology" element={<Methodology/>}/><Route path="*" element={<section className="container page"><h1>Page unavailable</h1><Link to="/">Back to home</Link></section>}/></Routes></main>
    <footer><div className="container footer"><Brand/><span>CM3720 · Historical vehicle valuation for Sri Lanka</span><a href={apiBase+'/docs'} target="_blank" rel="noreferrer"><CircleHelp size={16}/> API documentation</a></div></footer></>
}
const client = new QueryClient({defaultOptions:{queries:{retry:false,staleTime:300000,refetchOnWindowFocus:false}}})
createRoot(document.getElementById('root')!).render(<StrictMode><QueryClientProvider client={client}><BrowserRouter><App/></BrowserRouter></QueryClientProvider></StrictMode>)
