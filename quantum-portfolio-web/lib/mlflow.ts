import { mlflowApi } from './api'
import { useState, useEffect } from 'react'

export interface MLflowRun {
  run_id: string
  start_time: string
  end_time?: string
  status: string
  command: string
  metrics: Record<string, number>
  params: Record<string, string>
  tags: Record<string, string>
  artifacts: string[]
}

export interface MLflowExperiment {
  experiment_id: string
  name: string
  artifact_location: string
  lifecycle_stage: string
  tags: Record<string, string>
}

export interface MLflowMetric {
  key: string
  value: number
  timestamp: number
  step: number
}

export interface MLflowParam {
  key: string
  value: string
}

export interface MLflowTag {
  key: string
  value: string
}

export class MLflowClient {
  private baseUrl: string

  constructor(baseUrl: string = 'http://localhost:5000') {
    this.baseUrl = baseUrl
  }

  async getExperiments(): Promise<MLflowExperiment[]> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/experiments/list`)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      const data = await response.json()
      return data.experiments || []
    } catch (error) {
      console.error('Failed to fetch experiments:', error)
      return []
    }
  }

  async getRuns(experimentId?: string): Promise<MLflowRun[]> {
    try {
      const url = experimentId 
        ? `${this.baseUrl}/api/2.0/mlflow/runs/search`
        : `${this.baseUrl}/api/2.0/mlflow/runs/search`
      
      const requestBody = experimentId 
        ? { experiment_ids: [experimentId] }
        : {}

      const response = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }

      const data = await response.json()
      return data.runs || []
    } catch (error) {
      console.error('Failed to fetch runs:', error)
      return []
    }
  }

  async getRun(runId: string): Promise<MLflowRun | null> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/runs/get?run_id=${runId}`)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      const data = await response.json()
      return data.run || null
    } catch (error) {
      console.error('Failed to fetch run:', error)
      return null
    }
  }

  async getRunMetrics(runId: string): Promise<MLflowMetric[]> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/metrics/get-history?run_id=${runId}`)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      const data = await response.json()
      return data.metrics || []
    } catch (error) {
      console.error('Failed to fetch run metrics:', error)
      return []
    }
  }

  async getRunParams(runId: string): Promise<MLflowParam[]> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/runs/get?run_id=${runId}`)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      const data = await response.json()
      return data.run?.data?.params || []
    } catch (error) {
      console.error('Failed to fetch run params:', error)
      return []
    }
  }

  async getRunTags(runId: string): Promise<MLflowTag[]> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/runs/get?run_id=${runId}`)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      const data = await response.json()
      return data.run?.data?.tags || []
    } catch (error) {
      console.error('Failed to fetch run tags:', error)
      return []
    }
  }

  async getArtifacts(runId: string, path: string = ''): Promise<string[]> {
    try {
      const url = `${this.baseUrl}/api/2.0/mlflow/artifacts/list?run_id=${runId}&path=${path}`
      const response = await fetch(url)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      const data = await response.json()
      return data.files?.map((file: any) => file.path) || []
    } catch (error) {
      console.error('Failed to fetch artifacts:', error)
      return []
    }
  }

  async downloadArtifact(runId: string, artifactPath: string): Promise<Blob> {
    try {
      const url = `${this.baseUrl}/api/2.0/mlflow/artifacts/download?run_id=${runId}&path=${artifactPath}`
      const response = await fetch(url)
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
      return await response.blob()
    } catch (error) {
      console.error('Failed to download artifact:', error)
      throw error
    }
  }

  async createExperiment(name: string): Promise<string> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/experiments/create`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ name }),
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }

      const data = await response.json()
      return data.experiment_id
    } catch (error) {
      console.error('Failed to create experiment:', error)
      throw error
    }
  }

  async deleteRun(runId: string): Promise<void> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/runs/delete`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ run_id: runId }),
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
    } catch (error) {
      console.error('Failed to delete run:', error)
      throw error
    }
  }

  async restoreRun(runId: string): Promise<void> {
    try {
      const response = await fetch(`${this.baseUrl}/api/2.0/mlflow/runs/restore`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ run_id: runId }),
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }
    } catch (error) {
      console.error('Failed to restore run:', error)
      throw error
    }
  }

  // Utility methods for data processing
  formatRunForDisplay(run: MLflowRun): any {
    return {
      id: run.run_id,
      name: run.tags['mlflow.runName'] || run.run_id.slice(0, 8),
      status: run.status,
      startTime: new Date(run.start_time).toISOString(),
      endTime: run.end_time ? new Date(run.end_time).toISOString() : null,
      duration: run.end_time 
        ? new Date(run.end_time).getTime() - new Date(run.start_time).getTime()
        : Date.now() - new Date(run.start_time).getTime(),
      metrics: run.metrics,
      params: run.params,
      tags: run.tags,
      artifacts: run.artifacts,
    }
  }

  getRunSummary(run: MLflowRun): any {
    const metrics = run.metrics
    return {
      portfolioReturn: metrics.portfolio_return || 0,
      portfolioVolatility: metrics.portfolio_volatility || 0,
      sharpeRatio: metrics.sharpe_ratio || 0,
      maxDrawdown: metrics.max_drawdown || 0,
      numAssets: metrics.num_selected_assets || 0,
      solutionEnergy: metrics.solution_energy || 0,
    }
  }

  getRunParameters(run: MLflowRun): any {
    const params = run.params
    return {
      solverType: params.solver_type || 'unknown',
      riskAversion: parseFloat(params.risk_aversion || '0'),
      cardinalityK: parseInt(params.cardinality_k || '0'),
      qaoaDepth: parseInt(params.p_depth || '0'),
      qaoaShots: parseInt(params.shots || '0'),
      useHardware: params.use_hardware === 'true',
    }
  }
}

// Create a singleton instance
export const mlflowClient = new MLflowClient()

// React hooks for MLflow integration
export const useMLflowRuns = () => {
  const [runs, setRuns] = useState<MLflowRun[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const fetchRuns = async () => {
      try {
        setLoading(true)
        const data = await mlflowClient.getRuns()
        setRuns(data)
        setError(null)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to fetch runs')
      } finally {
        setLoading(false)
      }
    }

    fetchRuns()
    
    // Set up polling for real-time updates
    const interval = setInterval(fetchRuns, 30000) // Poll every 30 seconds
    
    return () => clearInterval(interval)
  }, [])

  return { runs, loading, error, refetch: () => mlflowClient.getRuns().then(setRuns) }
}

export const useMLflowRun = (runId: string) => {
  const [run, setRun] = useState<MLflowRun | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!runId) return

    const fetchRun = async () => {
      try {
        setLoading(true)
        const data = await mlflowClient.getRun(runId)
        setRun(data)
        setError(null)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to fetch run')
      } finally {
        setLoading(false)
      }
    }

    fetchRun()
  }, [runId])

  return { run, loading, error, refetch: () => mlflowClient.getRun(runId).then(setRun) }
}
