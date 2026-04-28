FROM node:20-slim

WORKDIR /app

COPY package*.json ./
RUN npm ci --omit=dev && npm cache clean --force

COPY . .

ENV NODE_ENV=production
ENV NPM_CONFIG_UPDATE_NOTIFIER=false
ENV PORT=8080

EXPOSE 8080

USER node

CMD ["sh", "-c", "npx --no-install adk web --host 0.0.0.0 --port ${PORT:-8080} /app/agent.ts"]
