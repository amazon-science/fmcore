<%
const modules = new Map();
for (const item of items) {
  const name = item.categories[0];
  if (!modules.has(name)) modules.set(name, []);
  modules.get(name).push(item);
}
%>

<% for (const name of [...modules.keys()].sort((left, right) => left.localeCompare(right))) { %>

:::: {.chapter-module}

## <%= name %>

```{=html}
<div class="chapter-grid">
<% for (const chapter of modules.get(name)) { %>
  <a class="chapter-card" href="<%= chapter.path %>"><%= chapter.title %></a>
<% } %>
</div>
```

::::

<% } %>
