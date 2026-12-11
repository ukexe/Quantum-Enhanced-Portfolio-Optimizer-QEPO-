import type { Metadata } from 'next'
import { Inter } from 'next/font/google'
import './globals.css'
import { Providers } from './providers'
import { Toaster } from 'react-hot-toast'
import { LinkedInLogo } from '@/components/LinkedInLogo'

const inter = Inter({ subsets: ['latin'] })

export const metadata: Metadata = {
  title: 'QEPO - Quantum Enhanced Portfolio Optimizer',
  description: 'Professional quantum-enhanced portfolio optimization platform with advanced QAOA algorithms, backtesting, and comprehensive analytics',
  keywords: ['quantum computing', 'portfolio optimization', 'QAOA', 'finance', 'investment', 'quantum finance', 'portfolio management'],
  authors: [{ name: 'QEPO Team' }],
}

export const viewport = {
  width: 'device-width',
  initialScale: 1,
  themeColor: '#0ea5e9',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className={inter.className}>
        <Providers>
          {children}
          <LinkedInLogo />
          <Toaster 
            position="top-right"
            toastOptions={{
              duration: 4000,
              style: {
                background: '#ffffff',
                color: '#1f2937',
                border: '1px solid #e5e7eb',
                borderRadius: '12px',
                boxShadow: '0 10px 40px -10px rgba(0, 0, 0, 0.15)',
                fontSize: '14px',
                fontWeight: '500',
              },
              success: {
                iconTheme: {
                  primary: '#10b981',
                  secondary: '#ffffff',
                },
              },
              error: {
                iconTheme: {
                  primary: '#ef4444',
                  secondary: '#ffffff',
                },
              },
            }}
          />
        </Providers>
      </body>
    </html>
  )
}
