# AutoValue LK deployment

## Local Docker demo

Use Docker with Linux containers, Docker BuildKit, Node.js, and npm. Run these
PowerShell commands from the repository root. The local target needs the existing
production artifacts and cleaned CSV. If they are missing, prepare them using
the training and reporting steps in [ML methodology](ml_methodology.md).

```powershell
docker buildx build --platform linux/amd64 --target local --load -t autovalue-api:local .
$artifacts = (Resolve-Path artifacts).Path
$cleaned = (Resolve-Path data/processed/sri_lanka_vehicle_prices_cleaned.csv).Path
docker run --rm --name autovalue-api --cpus 0.5 --memory 1g -p 127.0.0.1:8000:8000 `
  --mount "type=bind,source=$artifacts,target=/app/artifacts,readonly" `
  --mount "type=bind,source=$cleaned,target=/app/cleaned.csv,readonly" `
  --env AUTOVALUE_CLEANED=/app/cleaned.csv autovalue-api:local
```

In another terminal, run `Invoke-RestMethod http://127.0.0.1:8000/api/v1/health`.
After it reports ready, go to `frontend`, run `npm ci` and `npm run dev`,
and open `http://localhost:5173`. That origin is allowed by default.

## Environment settings

Vite reads `frontend/.env.local` or the shell's `VITE_API_BASE_URL`. Use
`frontend/.env.example` as a template. Development defaults to the local API.
Production builds require an explicit API origin and must be rebuilt when it
changes. Remote API origins require HTTPS. All `VITE_` values are browser-visible.

For direct Python runs, export backend settings in the shell using the root
`.env.example` as a reference. Docker reads settings passed with `--env-file`
or `--env`. Use container paths for overrides and omit them to use release image
defaults. `AUTOVALUE_CORS_ORIGINS` accepts comma-separated exact origins without
trailing slashes. An empty value denies cross-origin requests. Leave
`AUTOVALUE_DATASET_URL` blank until a public link is approved. Keep live env
files and signed URLs out of Git.

Port 8000 is the internal container contract for Uvicorn, Docker health checks,
and Azure ingress and probes. `PORT` applies to the Render bootstrap.

## Azure VM and virtual network

This setup runs the React frontend and FastAPI model on one Ubuntu VM. NGINX
serves the frontend and forwards `/api/v1/` to the Docker container. Both services
listen on the VM's loopback address. Your browser reaches the app through SSH.

Use an authorized Azure subscription and confirm that you can host the cleaned
dataset, derived artifacts, and sampled holdout prices returned by the API.
Review the estimated VM, disk, and public IP charges before creating resources.

### 1. Create the network and VM in Azure Portal

1. Create a resource group named `autovalue-vm-rg`. Use a single region for the
   network and VM, such as Central India if your subscription has quota there.
2. Search for **Virtual networks**, select **Create**, and name the network
   `autovalue-vnet`. Set the IPv4 address space to `10.42.0.0/16`. Under **IP
   addresses**, create or edit a subnet named `app-subnet` with `10.42.1.0/24`.
   Create the VNet. [Azure VNet quickstart](https://learn.microsoft.com/en-us/azure/virtual-network/quickstart-create-virtual-network)
3. Search for **Virtual machines** and create `autovalue-vm` in the same resource
   group and region. Choose **Ubuntu Server 24.04 LTS, x64 Gen2** and start with
   2 vCPUs and 4 GiB RAM for the demo. Select **SSH public key**, username
   `azureuser`, and **Generate new key pair**. Set **Public inbound ports** to
   **None** and choose a Standard SSD OS disk.
4. On **Networking**, select `autovalue-vnet` and `app-subnet`, create a Standard
   public IPv4 address, and select a **Basic** NIC network security group (NSG).
   Review and create the VM. Save the generated private key outside the repo.
   [Azure Linux VM quickstart](https://learn.microsoft.com/en-us/azure/virtual-machines/linux/quick-create-portal)
5. Open the VM's **Networking → Network settings**, then the NIC's NSG. Under
   **Inbound security rules**, add `Allow-SSH-My-IP` with source **IP Addresses**,
   value `<your public IPv4>/32`, source port `*`, destination **Any**,
   destination port `22`, protocol **TCP**, action **Allow**, and priority `100`.
   Check that this is the only custom inbound allow rule. If your public IP
   changes, update the source address. Copy the VM's public IP from **Overview**.
   [Azure NSG rules](https://learn.microsoft.com/en-us/azure/virtual-network/manage-network-security-group)

### 2. Build the frontend and transfer the release files

In PowerShell at the repository root, set the VM IP and key path. Use the ZIP
from a trusted packaging run. To regenerate it after training and reporting,
run `python -m ml.bundle` in the project's Python 3.11 development environment.

```powershell
$vmIp = '<VM public IPv4>'
$key = "$env:USERPROFILE\Downloads\autovalue-vm_key.pem"
$vm = "azureuser@$vmIp"
$bundleSha = (Get-FileHash artifacts/autovalue-render.zip -Algorithm SHA256).Hash.ToLowerInvariant()
$bundleSha  # Save this output for the VM build command.

Push-Location frontend
try {
  $env:VITE_API_BASE_URL = 'http://127.0.0.1:8080'
  npm.cmd ci
  if ($LASTEXITCODE -ne 0) { throw 'npm ci failed' }
  npm.cmd run build -- --configLoader runner
  if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed' }
} finally {
  Pop-Location
}

$archive = Join-Path $env:TEMP 'autovalue-vm.tar.gz'
tar.exe -czf $archive Dockerfile .dockerignore requirements.txt `
  backend/__init__.py backend/main.py backend/schemas.py backend/artifact_bundle.py `
  ml/__init__.py ml/explain.py ml/features.py ml/market_analysis.py ml/predict.py ml/preprocessing.py `
  artifacts/autovalue-render.zip frontend/dist
if ($LASTEXITCODE -ne 0) { throw 'Could not create the VM upload archive' }
scp -i $key $archive "${vm}:autovalue-vm.tar.gz"
if ($LASTEXITCODE -ne 0) { throw 'VM upload failed' }
ssh -i $key $vm
```

### 3. Start the app on the VM

Run these commands in the Ubuntu SSH session. Install Docker Engine and its
Buildx plugin using the [Docker Ubuntu installation steps](https://docs.docker.com/engine/install/ubuntu/),
then run the following. Replace the SHA placeholder with the PowerShell output.

```bash
sudo apt-get install -y nginx curl
mkdir -p ~/autovalue
tar -xzf ~/autovalue-vm.tar.gz -C ~/autovalue
cd ~/autovalue

sudo docker build --target release \
  --build-arg BUNDLE_SHA256='<paste SHA-256 here>' \
  -t autovalue-api:vm .
sudo docker run -d --name autovalue-api --restart unless-stopped \
  --memory 1g --cpus 1 -p 127.0.0.1:8000:8000 autovalue-api:vm
```

Wait for `curl -fsS http://127.0.0.1:8000/api/v1/health` to return
`{"status":"ready","model_ready":true}`. For a 503 or a container that exits,
check `sudo docker logs --tail 100 autovalue-api`.

```bash
sudo install -d /var/www/autovalue
sudo cp -a frontend/dist/. /var/www/autovalue/
sudo tee /etc/nginx/sites-available/autovalue >/dev/null <<'NGINX'
server {
    listen 127.0.0.1:8080;
    server_name localhost;
    root /var/www/autovalue;

    location /api/v1/ {
        proxy_pass http://127.0.0.1:8000;
    }

    location / {
        try_files $uri $uri/ /index.html;
    }
}
NGINX
sudo ln -sfn /etc/nginx/sites-available/autovalue /etc/nginx/sites-enabled/autovalue
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx
curl -fsS http://127.0.0.1:8080/api/v1/health
```

### 4. Open the site from Windows

In PowerShell with `$key` and `$vm` set, start the tunnel and leave it running.

```powershell
ssh -i $key -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8080 $vm
```

Open `http://127.0.0.1:8080`. Submit a valuation and check that the price and
SHAP explanation display. Open Market Insights and refresh the page to verify
the frontend route. If the tunnel times out, confirm the VM is running and
the NSG allows TCP 22 from your current public IPv4.

When finished, use **Stop** in Azure Portal and verify the VM is **Stopped
(deallocated)**. Disks and public IPv4 can still incur charges. When you no
longer need the demo, confirm the resource group contains only demo resources
before deleting it. [Azure VM billing states](https://learn.microsoft.com/en-us/azure/virtual-machines/states-billing)

## Restricted Azure Container Apps demo

Before provisioning, confirm that the subscription owner authorizes the demo
and that you have permission to upload the cleaned dataset, derived artifacts,
and sampled holdout prices exposed by the API. Confirm Container Apps
Consumption is available in the selected region and that the private registry
fits an active free allowance or is provided by your school at no cost to you.
The Azure for Students registry benefit is time-limited. Keep any existing
spending limit enabled and use the local demo if these checks cannot be met.
[Azure for Students eligibility](https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0170p/)
[Students Starter services](https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0144p/)
[Consumption billing](https://learn.microsoft.com/azure/container-apps/billing)

### Prepare the registry and image

With Azure CLI authenticated to the authorized subscription, verify the
subscription with `az account show`. Use a dedicated demo resource group.
Use an approved private ACR with admin access disabled, registry-level RBAC,
and ARM-audience authentication for managed-identity pulls. If creating a
registry solely for this demo, choose Standard only after confirming the free
benefit. The deploying account needs push permission and permission to assign
the registry-scoped `AcrPull` role.

```powershell
$subscription = '<authorized subscription ID>'
$group = 'autovalue-demo-rg'
$appName = 'autovalue-demo'
$identityName = 'autovalue-image-pull'
$region = '<approved Azure region>'
$registry = '<approved registry name>'
az account set --subscription $subscription
if ($LASTEXITCODE -ne 0) { throw 'Could not select the demo subscription.' }
az account show --query '{name:name,id:id}' -o table
az group create --name $group --location $region
$registryId = az acr show --name $registry --query id -o tsv
$registryServer = az acr show --name $registry --query loginServer -o tsv
$identity = az identity create --name $identityName --resource-group $group --location $region | ConvertFrom-Json
az role assignment create --assignee-object-id $identity.principalId `
  --assignee-principal-type ServicePrincipal --role AcrPull --scope $registryId
```

Stop if a command fails. Allow the role assignment to propagate before creating
the app. Use the following only for a trusted bundle whose hosting is approved.
The build verifies the bundle against the digest from the trusted packaging run.
Activate the project's Python 3.11 development environment before packaging.

```powershell
python -m ml.bundle
$bundleSha = '<SHA-256 printed by the trusted packaging run>'
$tag = '<unique release tag>'
$image = "$registryServer/autovalue-api:${tag}"
docker buildx build --platform linux/amd64 --target release --load `
  --build-arg "BUNDLE_SHA256=$bundleSha" -t $image .
docker run --rm --name autovalue-release --cpus 0.5 --memory 1g -p 127.0.0.1:8000:8000 $image
```

Test the release container as described below and stop it before pushing.

```powershell
az acr login --name $registry
docker push $image
$digest = az acr repository show --name $registry --image "autovalue-api:${tag}" --query digest -o tsv
```

### Deploy with reviewer access

Use each reviewer’s public IPv4 address, without a suffix. The template turns
each address into a single-address allow rule at app creation. It uses HTTPS,
port 8000 internally, one Consumption replica at most, automatic scale-to-zero,
and no log workspace. The frontend runs in each reviewer’s browser and uses the
default local origin.

```powershell
$reviewers = @('<your public IPv4>', '<reviewer public IPv4>')
$frontendOrigin = 'http://localhost:5173'
$datasetPublicationUrl = ''
$parameters = @{
  '$schema' = 'https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#'
  contentVersion = '1.0.0.0'
  parameters = @{
    appName = @{ value = $appName }
    location = @{ value = $region }
    registryServer = @{ value = $registryServer }
    imageDigest = @{ value = $digest }
    pullIdentityId = @{ value = $identity.id }
    reviewerIpv4Addresses = @{ value = $reviewers }
    frontendOrigin = @{ value = $frontendOrigin }
    datasetPublicationUrl = @{ value = $datasetPublicationUrl }
  }
}
$parameters | ConvertTo-Json -Depth 6 | Set-Content deploy/azure.local.json -Encoding utf8
az deployment group what-if --resource-group $group --template-file deploy/azure.bicep --parameters '@deploy/azure.local.json'
$apiUrl = az deployment group create --resource-group $group --template-file deploy/azure.bicep `
  --parameters '@deploy/azure.local.json' --query properties.outputs.apiUrl.value -o tsv
Invoke-RestMethod "$apiUrl/api/v1/health"
```

From the same terminal, set `$env:VITE_API_BASE_URL = $apiUrl` and start the
frontend from `frontend` with `npm run dev`. Reviewers use the same URL in
their own `VITE_API_BASE_URL` and visit `http://localhost:5173`. Run
`npm run build` with the same variable for a production build.

### Verify, roll back, and clean up

1. Run `python -m pytest` in the Python 3.11 development environment. With the
   container running, set `$env:VITE_API_BASE_URL = 'http://127.0.0.1:8000'`
   and run `npm run build` and `npm test` from `frontend`.
   Confirm valuation and SHAP, asking-price analysis, comparison, what-if, and
   market insights. An empty local artifact directory should return 503 from
   health. A wrong digest or incomplete ZIP should fail the release build.
2. Check the release container has UID 10001 with
   `docker exec autovalue-release id -u`. Watch `docker stats autovalue-release`
   during startup and concurrent explain or compare requests. Confirm a real
   prediction with an explanation and compare the response against the existing
   Python service for the same vehicle. Investigate any restarts, 503s, or
   memory failures before publishing the image.
3. Verify a real prediction over HTTPS from an allowed network and that an
   unlisted network is rejected. Let the app idle and check replica metrics
   reach zero. Time the next real prediction after scale-to-zero. Avoid
   scheduled pings and check subscription usage and credit after the demo.
4. Record the working digest. To roll back, substitute that digest in the
   deployment parameters and redeploy. Stop the Container App in Azure Portal
   if unexpected usage appears. At the end of the demo, delete the dedicated
   resource group after verifying its contents. If the registry is shared,
   remove only this demo's images and its registry role assignment.

For a command-line prediction check, set `$apiUrl` to the local or Azure API
origin and run the following from the repository root. It chooses an actual
supported input from the local production support data.

```powershell
$vehicle = Import-Csv artifacts/support.csv |
  Where-Object { $_.brand -eq 'TOYOTA' -and $_.model -eq 'AQUA' } |
  Select-Object -First 1
$body = @{
  brand = $vehicle.brand
  model = $vehicle.model
  manufacturing_year = [int]$vehicle.manufacturing_year
  mileage = [double]$vehicle.mileage
  engine_capacity = [double]$vehicle.engine_capacity
  fuel_type = $vehicle.fuel_type
  transmission = $vehicle.transmission
  include_explanation = $true
} | ConvertTo-Json
$result = Invoke-RestMethod "$apiUrl/api/v1/predict" -Method Post -ContentType 'application/json' -Body $body
if ($result.predicted_price -le 0 -or -not $result.explanation) {
  throw 'The API did not return a positive prediction with an explanation.'
}
```

## Render deployment

Train and test with Python 3.11. The running API loads the selected regressor,
two CatBoost quantile models, experiment metadata, support data, SHAP summary
and market data during lifespan startup.

1. Confirm rights to use the data and derived artifacts for hosting.
2. Run `python -m ml.bundle` after training and SHAP reporting. The command
   creates `artifacts/autovalue-render.zip` and prints its SHA-256 digest.
   Host the bundle privately behind a durable HTTPS download URL.
3. Set `AUTOVALUE_BUNDLE_URL` and `AUTOVALUE_BUNDLE_SHA256` to the URL and ZIP
   digest. Only load artifacts you trained or independently trust.
4. Connect the public source repo to Render using `render.yaml`.
   Set `AUTOVALUE_CORS_ORIGINS` to your future frontend's exact origin.
5. Verify `/api/v1/health`, a real POST to `/api/v1/predict` and `/docs`
   using the assigned HTTPS host. Record that URL only after verification.

A 503 health response indicates an incomplete or incompatible bundle. Check
deployment logs and ensure the package versions match experiment metadata.
Use one worker and choose a plan with memory above observed local peak usage.
Cold startup includes package import and bundle retrieval.


## Local benchmark

The selected model's local Windows run had a median inference time of 8.75 ms
without SHAP and 15.43 ms with SHAP over 30 warm calls each. Resident memory
after the benchmark was approximately 266 MiB. The complete ZIP was about
1.08 MiB. Measure startup and peak RSS on the chosen Render plan before
publishing its endpoint.
