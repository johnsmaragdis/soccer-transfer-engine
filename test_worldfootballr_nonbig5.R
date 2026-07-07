# =============================================================================
# worldfootballR — non-Big-5 FBref advanced-stats availability test
# =============================================================================
# Purpose: find out whether FBref actually HAS advanced stats (xG, progressive
# actions, defensive actions) for non-Big-5 leagues, and whether worldfootballR
# can pull them — something soccerdata could not (Cloudflare on individual
# league pages).
#
# Run:  Rscript test_worldfootballr_nonbig5.R
#
# READ THE OUTPUT THIS WAY — it distinguishes the two different failure modes:
#   * ACCESS failure  : the call errors / returns 0 rows  -> scraper/Cloudflare
#                       problem. FBref may still have the data; try ScraperFC.
#   * DATA absent     : rows return but the advanced columns are missing or all
#                       NA -> FBref genuinely lacks them for this league. No
#                       FBref scraper (worldfootballR OR ScraperFC) can fix that;
#                       you'd need Understat / Sofascore / a paid feed.
# =============================================================================

if (!requireNamespace("worldfootballR", quietly = TRUE)) {
  install.packages("worldfootballR", repos = "https://cloud.r-project.org")
}
library(worldfootballR)

# Non-Big-5 leagues to probe (country code, tier, label). FBref covers these;
# the question is whether advanced stat types are populated.
leagues <- list(
  list(country = "NED", tier = "1st", label = "Eredivisie"),
  list(country = "POR", tier = "1st", label = "Primeira Liga"),
  list(country = "ENG", tier = "2nd", label = "Championship")  # FBref has it (your TM data doesn't)
)
SEASON_END <- 2024

# Advanced columns we care about, by stat_type
key_cols <- list(
  shooting   = c("xG", "npxG"),                 # expected/shot quality
  possession = c("Carries_Prog", "PrgC", "PrgP"),  # progressive carries/passes (name varies by version)
  defense    = c("Tkl", "Int", "Blocks")        # defensive actions
)

probe_stat <- function(team_url, stat_type, cols) {
  out <- tryCatch(
    fb_player_season_stats(team_url, stat_type = stat_type),
    error = function(e) {
      cat(sprintf("      [%s] ACCESS ERROR: %s\n", stat_type, conditionMessage(e)))
      return(NULL)
    }
  )
  if (is.null(out) || nrow(out) == 0) {
    cat(sprintf("      [%s] returned 0 rows -> ACCESS issue\n", stat_type)); return(invisible())
  }
  present <- cols[cols %in% names(out)]
  if (length(present) == 0) {
    cat(sprintf("      [%s] rows OK (%d) but NONE of %s present -> DATA absent on FBref\n",
                stat_type, nrow(out), paste(cols, collapse = "/"))); return(invisible())
  }
  for (cc in present) {
    filled <- mean(!is.na(out[[cc]]))
    cat(sprintf("      [%s] %-13s present, %.0f%% non-NA\n", stat_type, cc, 100 * filled))
  }
}

for (lg in leagues) {
  cat(sprintf("\n=== %s (%s tier %s, %d) ===\n", lg$label, lg$country, lg$tier, SEASON_END))
  league_url <- tryCatch(
    fb_league_urls(country = lg$country, gender = "M",
                   season_end_year = SEASON_END, tier = lg$tier),
    error = function(e) { cat("  league URL error:", conditionMessage(e), "\n"); NULL }
  )
  if (is.null(league_url) || length(league_url) == 0) next

  team_urls <- tryCatch(fb_teams_urls(league_url),
                        error = function(e) { cat("  team URLs error:", conditionMessage(e), "\n"); NULL })
  if (is.null(team_urls) || length(team_urls) == 0) {
    cat("  no team URLs -> ACCESS issue at league level\n"); next
  }
  cat(sprintf("  %d teams found; probing first team: %s\n", length(team_urls), team_urls[1]))
  for (st in names(key_cols)) probe_stat(team_urls[1], st, key_cols[[st]])
  Sys.sleep(4)  # be polite to FBref between calls
}

# =============================================================================
# Cached-loader cross-check — bypasses LIVE FBref (Cloudflare) by reading
# worldfootballR's pre-scraped GitHub store. This separates the two diagnoses:
#   * if the cached loader returns rows but live fb_*() gave 403  -> the 403 is a
#     Cloudflare block on live scraping, NOT a data outage. Fixes: rate-limit +
#     retry, custom User-Agent, or ScraperFC (different request handling).
#   * NOTE the cached ADVANCED season-stats store is Big-5 ONLY. So this proves
#     access, not non-Big5 advanced availability — for that you still need a
#     successful live pull or a non-FBref source.
# =============================================================================
cat("\n=== Cached-loader cross-check (no live FBref request) ===\n")
res <- tryCatch(
  load_fb_match_results(country = "NED", gender = "M",
                        season_end_year = 2024, tier = "1st"),
  error = function(e) { cat("  load error:", conditionMessage(e), "\n"); NULL }
)
if (!is.null(res) && nrow(res) > 0) {
  cat(sprintf("  cached Eredivisie match results OK (%d rows) -> the live 403 is a\n", nrow(res)))
  cat("  Cloudflare block on live scraping, not a total outage. Try: longer\n")
  cat("  Sys.sleep between calls, a custom User-Agent, or ScraperFC.\n")
} else {
  cat("  cached loader also empty -> deeper access problem.\n")
}

cat("\nInterpretation guide:\n")
cat("  * 'present, >0% non-NA' for xG/PrgC/Tkl -> FBref has advanced stats for\n")
cat("     that league and worldfootballR pulled them. Done.\n")
cat("  * '403 / ACCESS' on live but cached cross-check OK -> Cloudflare block;\n")
cat("     retry with rate-limiting/UA or ScraperFC (FBref data MAY still exist).\n")
cat("  * 'DATA absent' (rows but no advanced cols) -> FBref lacks them for this\n")
cat("     league; no FBref scraper helps -> Understat/Sofascore/FotMob or paid.\n")
