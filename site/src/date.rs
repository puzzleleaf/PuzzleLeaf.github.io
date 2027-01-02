use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Date {
    year: i32,
    month: u32,
    day: u32,
}

impl FromStr for Date {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let bad = || format!("날짜는 2027-01-02처럼 적어요: {text}");
        let parts: Vec<u32> = text.split('-').map(str::parse).collect::<Result<_, _>>().map_err(|_| bad())?;
        let [year, month, day] = parts[..] else { return Err(bad()) };
        let date = Self { year: year as i32, month, day };
        if (1..=12).contains(&month) && (1..=date.month_days()).contains(&day) { Ok(date) } else { Err(bad()) }
    }
}

impl fmt::Display for Date {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

impl Date {
    fn month_days(&self) -> u32 {
        match self.month {
            4 | 6 | 9 | 11 => 30,
            2 if self.year % 4 == 0 && (self.year % 100 != 0 || self.year % 400 == 0) => 29,
            2 => 28,
            _ => 31,
        }
    }

    pub fn korean(&self) -> String {
        format!("{}년 {}월 {}일", self.year, self.month, self.day)
    }

    pub fn english(&self) -> String {
        const MONTHS: [&str; 12] =
            ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
        format!("{} {}, {}", MONTHS[self.month as usize - 1], self.day, self.year)
    }

    pub fn iso(&self) -> String {
        format!("{self}T00:00:00+09:00")
    }

    pub fn rfc822(&self) -> String {
        const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
        const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
        const SHIFT: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
        let y = if self.month < 3 { self.year - 1 } else { self.year };
        let weekday = (y + y / 4 - y / 100 + y / 400 + SHIFT[self.month as usize - 1] + self.day as i32) % 7;
        format!("{}, {:02} {} {} 00:00:00 +0900", DAYS[weekday as usize], self.day, MONTHS[self.month as usize - 1], self.year)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_checked_and_know_their_weekday() {
        let day: Date = "2027-01-02".parse().unwrap();
        assert_eq!(day.rfc822(), "Sat, 02 Jan 2027 00:00:00 +0900");
        assert_eq!("2024-02-29".parse::<Date>().unwrap().rfc822(), "Thu, 29 Feb 2024 00:00:00 +0900");
        for bad in ["2027-02-29", "2027-13-01", "2027-1", "어제"] {
            assert!(bad.parse::<Date>().is_err(), "{bad}");
        }
    }
}
