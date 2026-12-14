// Model-serving API on Azure App Service (Linux, Python 3.12), free tier.
//
// Why App Service F1 and not Container Apps: F1 costs nothing (no container registry to pay
// for), which is enough for a demo endpoint. Trade-off: the app sleeps when idle (first call
// after a pause takes ~20-30 s) and gets 60 CPU minutes a day.
// Deploy (what-if first): see infra/deploy.ps1.

@description('Azure region: the resource group region set by infra/deploy.ps1 (Indonesia Central).')
param location string = resourceGroup().location

@description('Globally unique app name: becomes https://<name>.azurewebsites.net')
param appName string

@description('App Service plan tier. F1 = free; B1 if the free quota is not enough.')
@allowed(['F1', 'B1'])
param skuName string = 'F1'

resource plan 'Microsoft.Web/serverfarms@2024-04-01' = {
  name: '${appName}-plan'
  location: location
  kind: 'linux'
  sku: {
    name: skuName
  }
  properties: {
    reserved: true // required for Linux plans
  }
}

resource app 'Microsoft.Web/sites@2024-04-01' = {
  name: appName
  location: location
  kind: 'app,linux'
  properties: {
    serverFarmId: plan.id
    httpsOnly: true // plain http is redirected to https
    siteConfig: {
      linuxFxVersion: 'PYTHON|3.12'
      // the package puts p2p/ next to api/, so no PYTHONPATH is needed
      appCommandLine: 'python -m uvicorn api.main:app --host 0.0.0.0 --port 8000'
      healthCheckPath: '/health'
      minTlsVersion: '1.2'
      ftpsState: 'Disabled' // code goes in by zip deploy only
      alwaysOn: false // not available on F1
    }
  }
}

resource settings 'Microsoft.Web/sites/config@2024-04-01' = {
  parent: app
  name: 'appsettings'
  properties: {
    SCM_DO_BUILD_DURING_DEPLOYMENT: 'true' // install requirements.txt on deploy
    WEBSITES_PORT: '8000'
  }
}

output url string = 'https://${app.properties.defaultHostName}'
