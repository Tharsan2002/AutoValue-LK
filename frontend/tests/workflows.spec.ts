import { test, expect, type Locator, type APIRequestContext } from '@playwright/test'
import type { Options, Overview, Performance } from '../src/api'
import { loadEnv } from 'vite'
import { resolveApiOrigin } from '../src/api-origin'

const production = process.env.TEST_PRODUCTION === '1'
const { VITE_API_BASE_URL } = loadEnv(production ? 'production' : 'development', process.cwd(), 'VITE_')
const api = resolveApiOrigin(VITE_API_BASE_URL, !production) + '/api/v1'
async function sample(request:APIRequestContext) {
  const options = await request.get(api+'/vehicles/options?brand=TOYOTA&model=AQUA')
  expect(options.ok()).toBeTruthy()
  return await options.json() as Options
}
async function fillVehicle(form:Locator,data:Options, variant=0) {
  await form.getByRole('combobox',{name:'Brand',exact:true}).selectOption('TOYOTA')
  await form.getByRole('combobox',{name:'Model',exact:true}).selectOption('AQUA')
  await form.getByRole('combobox',{name:'Fuel type',exact:true}).selectOption(data.combinations[0].fuel_type)
  await form.getByRole('combobox',{name:'Transmission',exact:true}).selectOption(data.combinations[0].transmission)
  await form.getByRole('spinbutton',{name:/Manufacture year/}).fill(String(data.ranges.manufacturing_year.min))
  await form.getByRole('spinbutton',{name:/Mileage/}).fill(String(variant?data.ranges.mileage.max:data.ranges.mileage.min))
  await form.getByRole('spinbutton',{name:/Engine capacity/}).fill(String(data.ranges.engine_capacity.min))
}
test('home uses backend stats and opens valuation',async({page,request})=>{
  const overview:Overview=await (await request.get(api+'/overview')).json()
  await page.goto('/')
  await expect(page.getByText('Valuation model online')).toBeVisible()
  await expect(page.getByText(overview.total.toLocaleString('en-LK'),{exact:true})).toBeVisible()
  await expect(page.getByAltText(/automotive photograph/i)).toBeVisible()
  await expect.poll(()=>page.getByAltText(/automotive photograph/i).evaluate((image:HTMLImageElement)=>image.naturalWidth)).toBeGreaterThan(0)
  await page.getByRole('link',{name:'Value Your Vehicle',exact:true}).click()
  await expect(page.getByRole('heading',{name:/What could your vehicle list for/})).toBeVisible()
})
test('valuation, SHAP, asking price and what-if use real API',async({page,request})=>{
  const data=await sample(request)
  await page.goto('/valuation')
  await expect(page.getByRole('button',{name:'Get valuation'})).toBeDisabled()
  await fillVehicle(page.getByRole('group',{name:'Vehicle specifications'}),data)
  await page.getByRole('button',{name:'Get valuation'}).click()
  await expect(page.getByText('Estimated listing price',{exact:true})).toBeVisible()
  await expect(page.getByRole('img',{name:'Individual SHAP contributions'}).locator('.main-svg').first()).toBeVisible()
  const asking=page.getByLabel(/Asking price \(/)
  await asking.fill('100')
  await page.getByRole('button',{name:'Analyze asking price'}).click()
  await expect(page.getByText(/absolute difference/)).toBeVisible()
  await page.getByRole('spinbutton',{name:/New value/}).fill(String(data.ranges.mileage.max))
  await page.getByRole('button',{name:'Run scenarios'}).click()
  await expect(page.getByText('Scenario estimate',{exact:true})).toBeVisible()
  await expect(page.getByRole('heading',{name:'Scenario contributions'})).toBeVisible()
})
test('compare vehicles and display real estimates',async({page,request})=>{
  const data=await sample(request)
  await page.goto('/compare')
  await fillVehicle(page.getByRole('group',{name:'Vehicle A'}),data)
  await fillVehicle(page.getByRole('group',{name:'Vehicle B'}),data,1)
  await page.getByRole('button',{name:'Compare vehicles'}).click()
  await expect(page.getByText('Vehicle A estimate',{exact:true})).toBeVisible()
  await expect(page.getByText('Vehicle B estimate',{exact:true})).toBeVisible()
  await expect(page.getByRole('heading',{name:'Specification comparison'})).toBeVisible()
  await expect(page.getByRole('heading',{name:'Vehicle B contributions'})).toBeVisible()
})
test('market filters, charts, empty state and reset',async({page})=>{
  await page.goto('/market')
  await expect(page.getByRole('img',{name:'Histogram of historical prices'}).locator('.main-svg').first()).toBeVisible()
  await page.getByRole('combobox',{name:'Brands',exact:true}).selectOption('TOYOTA')
  await page.getByRole('combobox',{name:'Models',exact:true}).selectOption('AQUA')
  await page.getByRole('button',{name:'Apply filters'}).click()
  await expect(page.getByText('Matching listings')).toBeVisible()
  await page.getByRole('spinbutton',{name:/From year/}).fill('1886')
  await page.getByRole('spinbutton',{name:/To year/}).fill('1886')
  await page.getByRole('button',{name:'Apply filters'}).click()
  await expect(page.getByText('No matching listings')).toBeVisible()
  await page.getByRole('button',{name:'Reset',exact:true}).click()
  await expect(page.getByText('Matching listings')).toBeVisible()
})
test('methodology fetches actual metrics and charts',async({page,request})=>{
  const {selected}:Performance=await (await request.get(api+'/model-performance')).json()
  await page.goto('/methodology')
  await expect(page.getByRole('table').getByText(/selected/i)).toContainText(new RegExp(selected.replace('_',' '),'i'))
  await expect(page.getByRole('heading',{name:'Prediction interval evaluation'})).toBeVisible()
  await expect(page.getByRole('img',{name:'Mean absolute SHAP contribution by feature'}).locator('.main-svg').first()).toBeVisible()
})
test('shows an API error and retries against the backend',async({page})=>{
  await page.route('**/api/v1/overview', route=>route.abort())
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('Could not reach the valuation API')
  await page.unroute('**/api/v1/overview')
  await page.getByRole('button',{name:'Try again'}).click()
  await expect(page.getByText('Historical listings',{exact:true})).toBeVisible()
})
test('mobile navigation and form remain usable',async({page})=>{
  await page.setViewportSize({width:390,height:844})
  await page.goto('/')
  await page.getByRole('navigation').getByRole('link',{name:'Valuation'}).click()
  await expect(page.getByRole('group',{name:'Vehicle specifications'})).toBeVisible()
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
})
