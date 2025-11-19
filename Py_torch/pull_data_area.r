# library(tigris)      # county shapefile
# library(tidycensus)  # socioeconomic data
# library(sf)
# library(spdep)
# counties <- tigris::counties(cb = TRUE, class = "sf")
# income <- tidycensus::get_acs(geography = "county", variables = "B19013_001", year = 2020)
# us_data <- merge(counties, income, by.x = "GEOID", by.y = "GEOID")
# us48 <- subset(us_data, !STATE_NAME %in% c("Alaska", "Hawaii", "Puerto Rico"))
# us48_proj <- st_transform(us48, 5070)  # NAD83 / Conus Albers
# sf_use_s2(FALSE)
# nb <- poly2nb(us48_proj, queen = TRUE)
# W_listw <- nb2listw(nb, style = "B", zero.policy = TRUE)
# W_mat <- nb2mat(nb, style = "B", zero.policy = TRUE)
# dim(W_mat)
rm(list = ls())
# https://www.epa.gov/outdoor-air-quality-data/download-daily-data PM 2.5 Data 
dat <- read.csv("C:/Users/Qi/Downloads/pm25sc.csv")
hist(dat$Daily.Mean.PM2.5.Concentration, breaks = 40,
 main = "Histogram of Daily Average PM2.5 in Santa Cruz during 2024",
 xlab = "PM2.5")


# ALL DATA 
library(dplyr)


files <- list.files(pattern = "daily_88101_.*\\.csv")

df_all <- do.call(rbind, lapply(files, read.csv))

df_sc_0007 <- df_all %>%
  filter(state_code == 6,
         county_code == 87,
         site_number == 7)

write.csv(df_sc_0007, "pm25_SantaCruz_site0007_all_years.csv", row.names = FALSE)
