import type { Citation } from './types'

/** '02-leave-policy.pdf' + page 2 -> 'leave policy · p.2' */
export const citationLabel = (c: Citation) =>
  [c.source.replace(/^\d+-/, '').replace(/\.\w+$/, '').replace(/-/g, ' '), c.page && `p.${c.page}`]
    .filter(Boolean)
    .join(' · ')
