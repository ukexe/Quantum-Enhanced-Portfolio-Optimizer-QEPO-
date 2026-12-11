import axios from 'axios'

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
})

// Request interceptor for logging
api.interceptors.request.use(
  (config) => {
    console.log(`API Request: ${config.method?.toUpperCase()} ${config.url}`)
    return config
  },
  (error) => {
    console.error('API Request Error:', error)
    return Promise.reject(error)
  }
)

// Response interceptor for error handling
api.interceptors.response.use(
  (response) => {
    return response
  },
  (error) => {
    console.error('API Response Error:', error)
    if (error.response?.status === 500) {
      throw new Error('Internal server error. Please try again later.')
    }
    throw error
  }
)

// Data Ingestion API
export const dataApi = {
  ingest: async (config: any) => {
    const response = await api.post('/data', config)
    return response.data
  },
  
  getStatus: async (jobId: string) => {
    const response = await api.get(`/data/status/${jobId}`)
    return response.data
  },
}

// Portfolio Optimization API
export const optimizationApi = {
  optimize: async (config: any) => {
    const response = await api.post('/optimize', config)
    return response.data
  },
  
  getStatus: async (jobId: string) => {
    const response = await api.get(`/optimize/status/${jobId}`)
    return response.data
  },
}

// Backtesting API
export const backtestApi = {
  run: async (config: any) => {
    const response = await api.post('/backtest', config)
    return response.data
  },
  
  getStatus: async (jobId: string) => {
    const response = await api.get(`/backtest/status/${jobId}`)
    return response.data
  },
}

// Reporting API
export const reportApi = {
  generate: async (config: { run_id: string; format: string; include_charts: boolean }) => {
    const response = await api.post('/report/generate', config, {
      responseType: 'blob',
    })
    return response.data
  },
  
  getData: async (runId: string) => {
    const response = await api.get(`/report/${runId}`)
    return response.data
  },
}

// MLflow API
export const mlflowApi = {
  getRuns: async () => {
    const response = await api.get('/mlflow/runs')
    return response.data
  },
  
  getRun: async (runId: string) => {
    const response = await api.get(`/mlflow/runs/${runId}`)
    return response.data
  },
  
  getExperiments: async () => {
    const response = await api.get('/mlflow/experiments')
    return response.data
  },
}

// Configuration API
export const configApi = {
  getConfigs: async () => {
    const response = await api.get('/configs')
    return response.data
  },
  
  getConfig: async (configName: string) => {
    const response = await api.get(`/configs/${configName}`)
    return response.data
  },
  
  saveConfig: async (configName: string, config: any) => {
    const response = await api.post('/configs', {
      name: configName,
      content: config,
    })
    return response.data
  },
  
  validateConfig: async (config: any) => {
    const response = await api.post('/configs/validate', config)
    return response.data
  },
}

// Job Management API
export const jobApi = {
  getJobs: async () => {
    const response = await api.get('/jobs')
    return response.data
  },
  
  getJob: async (jobId: string) => {
    const response = await api.get(`/jobs/${jobId}`)
    return response.data
  },
  
  cancelJob: async (jobId: string) => {
    const response = await api.post(`/jobs/${jobId}/cancel`)
    return response.data
  },
  
  deleteJob: async (jobId: string) => {
    const response = await api.delete(`/jobs/${jobId}`)
    return response.data
  },
  
  getJobLogs: async (jobId: string) => {
    const response = await api.get(`/jobs/${jobId}/logs`)
    return response.data
  },
}

// WebSocket connection for real-time updates
export class WebSocketManager {
  private ws: WebSocket | null = null
  private reconnectAttempts = 0
  private maxReconnectAttempts = 5
  private reconnectDelay = 1000

  connect(onMessage: (data: any) => void, onError?: (error: Event) => void) {
    const wsUrl = process.env.NEXT_PUBLIC_WS_URL || 'ws://localhost:8000/ws'
    
    this.ws = new WebSocket(wsUrl)
    
    this.ws.onopen = () => {
      console.log('WebSocket connected')
      this.reconnectAttempts = 0
    }
    
    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        onMessage(data)
      } catch (error) {
        console.error('Failed to parse WebSocket message:', error)
      }
    }
    
    this.ws.onclose = () => {
      console.log('WebSocket disconnected')
      this.attemptReconnect(onMessage, onError)
    }
    
    this.ws.onerror = (error) => {
      console.error('WebSocket error:', error)
      if (onError) onError(error)
    }
  }

  private attemptReconnect(onMessage: (data: any) => void, onError?: (error: Event) => void) {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      this.reconnectAttempts++
      console.log(`Attempting to reconnect (${this.reconnectAttempts}/${this.maxReconnectAttempts})`)
      
      setTimeout(() => {
        this.connect(onMessage, onError)
      }, this.reconnectDelay * this.reconnectAttempts)
    } else {
      console.error('Max reconnection attempts reached')
    }
  }

  disconnect() {
    if (this.ws) {
      this.ws.close()
      this.ws = null
    }
  }

  send(data: any) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data))
    } else {
      console.warn('WebSocket is not connected')
    }
  }
}

export const wsManager = new WebSocketManager()
