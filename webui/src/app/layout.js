import './globals.css'

export const metadata = {
  title: 'YouTube Slide Extractor',
  description: 'AI-Powered CLI Tool and Web UI',
}

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <head>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap" rel="stylesheet" />
      </head>
      <body>{children}</body>
    </html>
  )
}
