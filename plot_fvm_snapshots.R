# plot_fvm_snapshots.R
library(ggplot2)

plot_fvm_csv <- function(csv_file, title_txt, out_png,
                         hvac_mode = c("off", "fresh", "recirc"),
                         season = c("summer", "winter")) {
  hvac_mode <- match.arg(hvac_mode)
  season    <- match.arg(season)
  
  df <- read.csv(csv_file)
  xs <- sort(unique(df$x))
  zs <- sort(unique(df$z))
  
  # Subsample quiver grid cleanly
  df_vec <- df[df$x %in% xs[seq(3, length(xs), by = 3)] &
                 df$z %in% zs[seq(2, length(zs), by = 2)], ]
  df_vec$spd <- sqrt(df_vec$u^2 + df_vec$w^2)
  df_vec <- df_vec[df_vec$spd > 1e-3, ]
  
  # Scale arrows so 95th-percentile velocity has a legible 0.12 m shaft
  v_ref <- as.numeric(quantile(df_vec$spd, 0.95, na.rm = TRUE))
  if (!is.finite(v_ref) || v_ref <= 0) v_ref <- 1.0
  arrow_scale <- 0.12 / v_ref
  df_vec$dx <- pmax(pmin(df_vec$u * arrow_scale, 0.16), -0.16)
  df_vec$dz <- pmax(pmin(df_vec$w * arrow_scale, 0.16), -0.16)
  
  p <- ggplot() +
    # 1. Tracer concentration field
    geom_tile(data = df, aes(x = x, y = z, fill = Conc)) +
    
    # 2. Subtle recirculation streamfunction contours (rotational psi)
    geom_contour(data = df, aes(x = x, y = z, z = psi),
                 color = "white", linewidth = 0.35, bins = 10, alpha = 0.45) +
    
    # 3. Lateral side-window frames (dashed outlines on doors, z in [0.55, 1.08])
    annotate("rect", xmin = 0.65, xmax = 1.30, ymin = 0.55, ymax = 1.08,
             fill = NA, color = "#00E5FF", linetype = "dashed", linewidth = 0.65) +
    annotate("rect", xmin = 1.45, xmax = 2.08, ymin = 0.55, ymax = 1.08,
             fill = NA, color = "#00E5FF", linetype = "dashed", linewidth = 0.65) +
    annotate("text", x = 0.975, y = 1.03, label = "Front Window",
             color = "#00E5FF", size = 2.8, fontface = "bold") +
    annotate("text", x = 1.765, y = 1.03, label = "Rear Window",
             color = "#00E5FF", size = 2.8, fontface = "bold") +
    
    # 4. Open moonroof aperture on ceiling (x in [0.95, 1.55], z = 1.18)
    annotate("rect", xmin = 0.95, xmax = 1.55, ymin = 1.155, ymax = 1.18,
             fill = "#00E5FF", color = NA) +
    annotate("text", x = 1.25, y = 1.13, label = "Moonroof",
             color = "#00E5FF", size = 2.8, fontface = "bold") +
    
    # 5. Solid 2nd-row seatback baffle (x = 2.08 m, height = 0.62 m) + cargo boundary
    annotate("rect", xmin = 2.06, xmax = 2.11, ymin = 0.0, ymax = 0.63,
             fill = "#222222", color = "white", linewidth = 0.35) +
    annotate("text", x = 2.03, y = 0.31, label = "2nd-Row Seatback",
             angle = 90, color = "white", size = 2.6, fontface = "bold") +
    geom_vline(xintercept = 2.15, linetype = "dotted", color = "white", alpha = 0.65) +
    annotate("text", x = 2.50, y = 1.11, label = "Rear Cargo Bay",
             color = "white", size = 3.0, fontface = "bold", alpha = 0.85) +
    
    # 6. Total velocity field arrows (u, w)
    geom_segment(
      data = df_vec,
      aes(x = x, y = z, xend = x + dx, yend = z + dz),
      arrow = arrow(length = unit(0.11, "cm"), type = "closed"),
      color = "#111111", linewidth = 0.38, alpha = 0.85
    ) +
    
    scale_fill_viridis_c(name = "Tracer C\n(1=init, 0=fresh)", limits = c(0, 1)) +
    coord_fixed(ratio = 1, xlim = c(0, 2.85), ylim = c(0, 1.18), expand = FALSE) +
    labs(
      title = title_txt,
      subtitle = sprintf("Dashed cyan: lateral side windows | Solid cyan: moonroof | Black arrows: total velocity (95th pct = %.2f m/s)", v_ref),
      x = "Cabin Length x [m] (0 = Windshield Cowl, 2.85 = Rear Tailgate)",
      y = "Cabin Height z [m]"
    ) +
    theme_minimal(base_size = 11.5) +
    theme(panel.grid = element_blank())
  
  # Optional HVAC vent indicators
  if (hvac_mode != "off") {
    if (season == "winter") {
      p <- p + annotate("rect", xmin = 0.22, xmax = 0.54, ymin = 0.04, ymax = 0.22,
                        fill = NA, color = "#FF6D00", linewidth = 0.7)
    } else {
      p <- p + annotate("rect", xmin = 0.06, xmax = 0.34, ymin = 0.64, ymax = 0.88,
                        fill = NA, color = "#FF6D00", linewidth = 0.7)
    }
    if (hvac_mode == "recirc") {
      p <- p + annotate("rect", xmin = 0.04, xmax = 0.20, ymin = 0.24, ymax = 0.52,
                        fill = NA, color = "#FFEA00", linetype = "dotted", linewidth = 0.7)
    }
  }
  
  ggsave(out_png, plot = p, width = 10.5, height = 4.6, dpi = 300)
  invisible(p)
}

plot_fvm_csv("passport_v5_off_snap_winter_20mph_20F_t30s.csv",
             "Winter | 20 mph | dT = 20 F | HVAC Off | t = 30 s",
             "winter_20mph_off_30s.png", hvac_mode = "off", season = "winter")
plot_fvm_csv("passport_v5_off_snap_summer_20mph_20F_t30s.csv",
             "Summer | 20 mph | dT = 20 F | HVAC Off | t = 30 s",
             "summer_20mph_off_30s.png", hvac_mode = "off", season = "summer")
