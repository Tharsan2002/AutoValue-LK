import { AlertCircle, RefreshCw, SearchX } from 'lucide-react'
import type { ReactNode } from 'react'
import { Button } from './ui/button'

export function PageHeader({ subtitle, title, children }: {subtitle:string;title:string;children:ReactNode}) {
  return <header className="page-heading"><p className="eyebrow">{subtitle}</p><h1>{title}</h1><p>{children}</p></header>
}
export function Loading({label='Loading data…'}:{label?:string}) {
  return <div className="surface loading" role="status"><span>{label}</span><i/><i/><i/></div>
}
export function ErrorNotice({error,retry}:{error:Error;retry?:()=>void}) {
  return <div className="notice error" role="alert"><AlertCircle size={19}/><div><strong>Something went wrong</strong><p>{error.message}</p>{retry && <Button type="button" variant="outline" onClick={retry}><RefreshCw size={15}/> Try again</Button>}</div></div>
}
export function Empty({title,children}:{title:string;children:ReactNode}) {
  return <div className="empty"><SearchX size={30}/><strong>{title}</strong><p>{children}</p></div>
}
export function Stat({label,value}:{label:string;value:ReactNode}) {
  return <div className="stat"><strong>{value}</strong><span>{label}</span></div>
}
export function Section({title,description,children}:{title:string;description?:string;children:ReactNode}) {
  return <section className="surface"><h2>{title}</h2>{description && <p className="muted section-description">{description}</p>}{children}</section>
}
