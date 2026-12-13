# --- Stage 1: build the React app into static files (dist/) ---------------------------
FROM node:22-alpine AS build
WORKDIR /app

# Dependencies first, code second: Docker reuses the slow `npm ci` layer
# when only our code changed. `npm ci` installs exactly what package-lock.json says.
COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build

# --- Stage 2: serve the files with nginx -----------------------------------------------
# Only dist/ is copied over: no Node, no node_modules, no source code -> small image.
# "unprivileged" variant runs nginx as a non-root user (listens on 8080 instead of 80).
FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
