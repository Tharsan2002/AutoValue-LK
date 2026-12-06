import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir:'./tests', timeout:45000, workers:1,
  use:{baseURL:'http://localhost:5173',channel:process.env.PLAYWRIGHT_CHANNEL || undefined, trace:'retain-on-failure'},
  webServer:{command:process.env.TEST_PRODUCTION === '1' ? 'npm run preview -- --host localhost --port 5173 --strictPort' : 'npm run dev',url:'http://localhost:5173',reuseExistingServer:true},
})
