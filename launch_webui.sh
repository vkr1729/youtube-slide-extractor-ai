#!/bin/bash
cd "$(dirname "$0")/webui" || exit
echo "Starting Next.js Server..."
# Launch browser after a slight delay
(sleep 2 && xdg-open http://localhost:3000) &
npm run dev
