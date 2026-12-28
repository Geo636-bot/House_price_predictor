"""The built-in countries: where their data comes from and what it contains.

To add a country, write a new Country(...) and add it to the COUNTRIES list.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Country:
    name: str
    covers: str  # which homes, when, and what kind of prices
    currency: str
    dataset: str  # the dataset's name on kaggle.com
    version: int  # always use this version, so updates can't break the program
    csv_name: str
    price: str  # the column with the price
    place: str  # the column with the city or neighbourhood
    surface: str  # the column with the size
    price_per_unit: tuple[float, float]  # anything outside this is a typo
    columns: dict[str, str]  # column in the file -> question for the user
    same_home: list[str]  # rows where all of these match are the same home
    required: list[str]  # questions that can't be skipped
    limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    fix: Callable[[pd.DataFrame], pd.DataFrame] | None = None


# --- Small repairs that only one country's file needs -------------------------


def fix_romania(df):
    # Floors are text ("Parter", "3", ...). Others, like "Mansarda", go blank.
    floors = df["level"].replace({"Parter": "0", "Demisol": "-1"})
    return df.assign(floor=pd.to_numeric(floors, errors="coerce"))


def fix_poland(df):
    types = {
        "blockOfFlats": "block of flats",
        "apartmentBuilding": "apartment building",
    }
    return df.assign(city=df["city"].str.title(), type=df["type"].replace(types))


def fix_portugal(df):
    # The file also has land, shops, farms and so on.
    return df[df["Type"].isin(["Apartment", "House"])]


def fix_spain(df):
    # "Neighborhood 23: Malasaña-Universidad (5196.25 €/m2) - District 4: Centro"
    # Keep only the name: the average price would give the answer away.
    area = df["neighborhood_id"].str.extract(r"^Neighborhood \d+: (.*?) \(")[0]
    home_types = {
        "HouseType 1: Pisos": "flat",
        "HouseType 2: Casa o chalet": "house",
        "HouseType 4: Dúplex": "duplex",
        "HouseType 5: Áticos": "penthouse",
    }
    floor = df["floor"].replace({"Bajo": "0"})
    floor = floor.mask(floor.str.startswith("Entreplanta", na=False), "0")
    floor = floor.mask(floor.str.contains("ótano", na=False), "-1")
    df = df.assign(
        area=area,
        home_type=df["house_type_id"].map(home_types),
        floor=pd.to_numeric(floor, errors="coerce"),
    )
    # These are only filled in when the home has them, so blank means "no".
    for column in ["has_ac", "has_pool", "has_terrace"]:
        df[column] = df[column].notna()
    return df


def fix_uk(df):
    # "SW19 8NY" -> "SW19", the part of the postcode that names the district.
    return df.assign(district=df["Postal Code"].str.split().str[0])


def fix_usa(df):
    # A postcode is a name, not a quantity, so treat it as text.
    return df.assign(zipcode=df["zipcode"].astype(str))


def fix_australia(df):
    types = {"h": "house", "u": "unit", "t": "townhouse"}
    return df.assign(Type=df["Type"].map(types))


# --- The countries ------------------------------------------------------------

COUNTRIES = [
    Country(
        name="Romania",
        covers="flats in Bucharest, 2021 asking prices",
        currency="EUR",
        dataset="acatalin14/bucharest-house-prices-september-2020",
        version=3,
        csv_name="house_sales_april_2021.csv",
        price="price",
        place="location_area",
        surface="useful_surface",
        price_per_unit=(400, 8000),
        columns={
            "location_area": "Neighbourhood",
            "useful_surface": "Useful surface (m2)",
            "rooms_count": "Rooms",
            "bathrooms_count": "Bathrooms",
            "construction_year": "Construction year",
            "floor": "Floor (0 = ground)",
            "max_level": "Floors in the building",
            "subway_dist": "Metres to the metro",
            "partitioning": "Layout",
            "comfort": "Comfort class",
            "furnished": "Furnished",
            "heater_owner": "Own heating",
        },
        same_home=[
            "location_area",
            "rooms_count",
            "useful_surface",
            "level",
            "max_level",
            "construction_year",
        ],
        required=["location_area", "useful_surface", "rooms_count"],
        limits={"rooms_count": (1, 6), "subway_dist": (0, 20_000)},
        fix=fix_romania,
    ),
    Country(
        name="Poland",
        covers="flats in 15 cities, 2024 asking prices",
        currency="PLN",
        dataset="krzysztofjamroz/apartment-prices-in-poland",
        version=9,
        csv_name="apartments_pl_2024_06.csv",
        price="price",
        place="city",
        surface="squareMeters",
        price_per_unit=(3000, 40_000),
        columns={
            "city": "City",
            "squareMeters": "Surface (m2)",
            "rooms": "Rooms",
            "centreDistance": "Km to the city centre",
            "buildYear": "Construction year",
            "floor": "Floor",
            "floorCount": "Floors in the building",
            "type": "Building type",
            "condition": "Condition",
            "hasElevator": "Elevator",
            "hasParkingSpace": "Parking space",
            "hasBalcony": "Balcony",
        },
        same_home=[
            "city",
            "squareMeters",
            "rooms",
            "floor",
            "floorCount",
            "buildYear",
            "latitude",
            "longitude",
        ],
        required=["city", "squareMeters", "rooms"],
        fix=fix_poland,
    ),
    Country(
        name="Portugal",
        covers="flats and houses, 2024-2026 asking prices",
        currency="EUR",
        dataset="luvathoms/portugal-real-estate-2024",
        version=181,
        csv_name="portugal_listinigs.csv",
        price="Price",
        place="City",
        surface="LivingArea",
        price_per_unit=(100, 15_000),
        columns={
            "City": "Municipality",
            "LivingArea": "Living area (m2)",
            "Type": "Home type",
            "NumberOfBedrooms": "Bedrooms",
            "NumberOfBathrooms": "Bathrooms",
            "ConstructionYear": "Construction year",
            "Parking": "Parking spaces",
            "Elevator": "Elevator",
            "EnergyCertificate": "Energy certificate",
            "ConservationStatus": "Condition",
        },
        same_home=[
            "City",
            "Town",
            "Type",
            "LivingArea",
            "NumberOfBathrooms",
            "ConstructionYear",
            "Floor",
        ],
        required=["City", "LivingArea", "Type"],
        limits={
            "LivingArea": (15, 1000),
            "NumberOfBedrooms": (0, 12),
            "NumberOfBathrooms": (0, 12),
        },
        fix=fix_portugal,
    ),
    Country(
        name="Spain",
        covers="homes in Madrid, 2020 asking prices",
        currency="EUR",
        dataset="mirbektoktogaraev/madrid-real-estate-market",
        version=1,
        csv_name="houses_Madrid.csv",
        price="buy_price",
        place="area",
        surface="sq_mt_built",
        price_per_unit=(700, 15_000),
        columns={
            "area": "Neighbourhood",
            "sq_mt_built": "Built surface (m2)",
            "n_rooms": "Bedrooms",
            "n_bathrooms": "Bathrooms",
            "home_type": "Home type",
            "floor": "Floor (0 = ground)",
            "built_year": "Construction year",
            "has_lift": "Elevator",
            "is_exterior": "Faces the street",
            "is_renewal_needed": "Needs renovation",
            "has_parking": "Parking",
            "has_ac": "Air conditioning",
            "has_pool": "Pool",
            "has_terrace": "Terrace",
        },
        same_home=["area", "sq_mt_built", "n_rooms", "n_bathrooms", "floor"],
        required=["area", "sq_mt_built", "n_rooms"],
        limits={"n_rooms": (0, 12), "built_year": (1700, 2022)},
        fix=fix_spain,
    ),
    Country(
        name="United Kingdom",
        covers="homes in and around London, 2020 asking prices",
        currency="GBP",
        dataset="arnavkulkarni/housing-prices-in-london",
        version=1,
        csv_name="London.csv",
        price="Price",
        place="district",
        surface="Area in sq ft",
        price_per_unit=(200, 6000),
        # Bathrooms and receptions are left out: in this file they are always
        # equal to the bedrooms, so they can't be real.
        columns={
            "district": "Postcode district (like SW6)",
            "Area in sq ft": "Surface (sq ft)",
            "No. of Bedrooms": "Bedrooms",
            "House Type": "Home type",
        },
        same_home=["Postal Code", "Area in sq ft", "No. of Bedrooms"],
        required=["district", "Area in sq ft"],
        fix=fix_uk,
    ),
    Country(
        name="United States",
        covers="houses in the Seattle area, 2014-2015 sale prices",
        currency="USD",
        dataset="harlfoxem/housesalesprediction",
        version=1,
        csv_name="kc_house_data.csv",
        price="price",
        place="zipcode",
        surface="sqft_living",
        price_per_unit=(50, 1000),
        columns={
            "zipcode": "ZIP code (like 98103)",
            "sqft_living": "Living area (sq ft)",
            "bedrooms": "Bedrooms",
            "bathrooms": "Bathrooms",
            "floors": "Floors",
            "sqft_lot": "Land (sq ft)",
            "yr_built": "Construction year",
            "condition": "Condition (1 = poor, 5 = very good)",
            "grade": "Build quality (1-13, 7 = average)",
            "view": "View (0 = none, 4 = excellent)",
            "waterfront": "On the waterfront",
        },
        same_home=["id"],
        required=["zipcode", "sqft_living", "bedrooms"],
        limits={"bedrooms": (0, 10)},
        fix=fix_usa,
    ),
    Country(
        name="Australia",
        covers="homes in Melbourne, 2016-2017 sale prices",
        currency="AUD",
        dataset="dansbecker/melbourne-housing-snapshot",
        version=5,
        csv_name="melb_data.csv",
        price="Price",
        place="Suburb",
        surface="BuildingArea",
        price_per_unit=(1000, 40_000),
        columns={
            "Suburb": "Suburb",
            "BuildingArea": "Building area (m2)",
            "Rooms": "Rooms",
            "Type": "Home type",
            "Bathroom": "Bathrooms",
            "Car": "Parking spaces",
            "Landsize": "Land (m2)",
            "YearBuilt": "Construction year",
            "Distance": "Km to the city centre",
        },
        same_home=["Suburb", "Address"],
        required=["Suburb", "BuildingArea", "Rooms"],
        limits={
            "BuildingArea": (15, 1000),
            "Landsize": (1, 10_000),
            "YearBuilt": (1800, 2018),
        },
        fix=fix_australia,
    ),
]
