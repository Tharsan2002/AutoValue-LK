targetScope = 'resourceGroup'

@minLength(2)
@maxLength(24)
param appName string = 'autovalue-demo'
param location string = resourceGroup().location
param registryServer string
param imageDigest string
param pullIdentityId string
@description('Exact browser origin for the reviewer frontend.')
@minLength(1)
param frontendOrigin string
param datasetPublicationUrl string = ''

@description('Public IPv4 addresses of the demo owner and reviewers, without a CIDR suffix.')
@minLength(1)
param reviewerIpv4Addresses string[]

var port = 8000
var healthPath = '/api/v1/health'

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${appName}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'none'
    }
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${pullIdentityId}': {}
    }
  }
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      registries: [
        {
          server: registryServer
          identity: pullIdentityId
        }
      ]
      ingress: {
        external: true
        allowInsecure: false
        targetPort: port
        transport: 'auto'
        ipSecurityRestrictions: [for (address, index) in reviewerIpv4Addresses: {
          name: 'reviewer-${index}'
          action: 'Allow'
          ipAddressRange: '${address}/32'
        }]
      }
    }
    template: {
      containers: [
        {
          name: 'api'
          image: '${registryServer}/autovalue-api@${imageDigest}'
          env: [
            {
              name: 'AUTOVALUE_CORS_ORIGINS'
              value: frontendOrigin
            }
            {
              name: 'AUTOVALUE_DATASET_URL'
              value: datasetPublicationUrl
            }
          ]
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          probes: [
            {
              type: 'Startup'
              httpGet: {
                path: healthPath
                port: port
              }
              periodSeconds: 2
              timeoutSeconds: 2
              failureThreshold: 30
            }
            {
              type: 'Readiness'
              httpGet: {
                path: healthPath
                port: port
              }
              periodSeconds: 5
              timeoutSeconds: 2
              failureThreshold: 3
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0
        maxReplicas: 1
        rules: [
          {
            name: 'http'
            http: {
              metadata: {
                concurrentRequests: '5'
              }
            }
          }
        ]
      }
    }
  }
}

output apiUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
